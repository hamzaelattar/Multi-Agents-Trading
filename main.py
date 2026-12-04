"""Command line entry point for the Kronos trading architecture."""

import argparse
import os
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runs" / "kronos_joint_runtime"
SPLITS = ("train", "validation", "test")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "vae", "joint", "backtest"), required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, help="Override the output directory.")
    parser.add_argument("--device", help="Override the configured PyTorch device.")
    parser.add_argument("--resume", action="store_true", help="Resume the latest VAE or joint checkpoint.")
    parser.add_argument("--extract", action="store_true", help="Compute or resume Kronos features.")
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument("--limit", type=int, help="Maximum new Kronos windows per selected split.")
    parser.add_argument("--kronos-source", type=Path, help="Path to the upstream Kronos source.")
    args = parser.parse_args()
    if args.resume and args.phase not in ("vae", "joint"):
        parser.error("--resume requires --phase vae or --phase joint")
    if args.extract and args.phase != "prepare":
        parser.error("--extract requires --phase prepare")
    if args.limit is not None and (not args.extract or args.limit <= 0):
        parser.error("--limit requires --extract and a positive value")
    return args


def _validate_config(config):
    required_positive = {
        "run": ("torch_threads",),
        "kronos": ("chunk_size", "commit_every"),
        "vae": ("epochs", "batch_size", "learning_rate"),
        "qrdqn": ("buffer_size", "batch_size", "train_freq", "gradient_steps", "target_update_interval"),
        "sac": ("buffer_size", "batch_size", "train_freq", "gradient_steps", "target_update_interval"),
        "joint": ("total_timesteps", "log_every", "checkpoint_every"),
        "validation": ("every",),
    }
    for section, fields in required_positive.items():
        for key in fields:
            if config[section][key] <= 0:
                raise ValueError(f"{section}.{key} doit être positif.")
    for name in ("qrdqn", "sac"):
        if config[name]["buffer_size"] < config[name]["batch_size"]:
            raise ValueError(f"{name}.buffer_size doit être au moins égal à batch_size.")
        if config[name]["learning_starts"] < 0:
            raise ValueError(f"{name}.learning_starts ne peut pas être négatif.")
    if not 0 < config["qrdqn"]["alpha"] <= 1 or not 0 <= config["qrdqn"]["risk_aversion"] <= 1:
        raise ValueError("Alpha doit appartenir à ]0, 1] et la pénalité de risque à [0, 1].")
    if config["validation"]["max_steps"] is not None and config["validation"]["max_steps"] <= 0:
        raise ValueError("validation.max_steps doit être positif ou null.")
    if config["environment"]["max_positions"] != 20:
        raise ValueError("Cette architecture attend 20 emplacements de positions.")


def main():
    args = arguments()
    local_dependencies = RUNTIME / "python"
    if local_dependencies.is_dir():
        sys.path.append(str(local_dependencies))

    import numpy as np
    import torch
    import yaml

    from kronos_architect import all as core
    from kronos_architect.kronos_cache import KronosCache

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    _validate_config(config)
    output = (args.output or ROOT / config["run"]["output"]).resolve()
    device = args.device or config["run"]["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA a été sélectionné mais n'est pas disponible.")
    seed = config["run"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["run"]["torch_threads"])

    datasets = dict(zip(SPLITS, core.charger_datasets(), strict=True))
    if args.phase == "prepare":
        names = SPLITS if args.split == "all" else (args.split,)
    else:
        names = ("test",) if args.phase == "backtest" else ("train", "validation")
    caches = {
        name: KronosCache(
            output / "cache" / name, datasets[name], seed=seed, chunk_size=config["kronos"]["chunk_size"]
        )
        for name in names
    }

    if args.phase == "prepare":
        encoder = None
        if args.extract and any(not cache.complete for cache in caches.values()):
            source = args.kronos_source or (
                core.KRONOS_PATH if core.KRONOS_PATH.is_dir() else RUNTIME / "Kronos"
            )
            if not (source / "model" / "kronos.py").is_file():
                raise FileNotFoundError(
                    f"Source de Kronos introuvable dans {source}. Utiliser --kronos-source."
                )
            sys.path.insert(0, str(source.resolve()))
            os.environ.setdefault("HF_HOME", str(RUNTIME / "weights"))
            encoder = core.KronosEncoder(device=device)
        for name, cache in caches.items():
            if encoder is not None and not cache.complete:
                print(f"Extraction {name} sur {device} à partir de la fenêtre {cache.completed + 1}", flush=True)
                cache.extract(
                    encoder,
                    limit=args.limit,
                    commit_every=config["kronos"]["commit_every"],
                    progress=lambda done, total: print(f"{name}: {done}/{total} fenêtres mises en cache", flush=True),
                )
            else:
                print(f"{name}: {cache.completed}/{len(datasets[name])} fenêtres mises en cache", flush=True)
        return

    if args.phase == "vae":
        from kronos_architect.train_vae import train_vae

        train_vae(caches["train"], caches["validation"], output, config, device, resume=args.resume)
    elif args.phase == "joint":
        from kronos_architect.train_joint import train_joint

        train_joint(
            datasets["train"], datasets["validation"], caches["train"], caches["validation"],
            output, config, device, resume=args.resume,
        )
    else:
        from kronos_architect.backtest import backtest

        backtest(datasets["test"], caches["test"], output, device)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        raise SystemExit(f"Erreur | {exc}") from exc
