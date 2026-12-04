"""Evaluate the best joint checkpoint once on the held-out test split."""

import hashlib
import json

from .checkpoint_manager import JointCheckpoints, atomic_file, writer_lock
from .train_joint import RiskQRDQN
from .train_vae import load_frozen_vae
from .validation import evaluate, save_curve


def backtest(dataset, cache, output, device):
    cache.require_complete()
    checkpoints = JointCheckpoints(output / "joint")
    with writer_lock(checkpoints.directory):
        qr, sac, state = checkpoints.load("best", RiskQRDQN, device, with_replay=False)
    vae_path = output / "vae" / "best.pt"
    with vae_path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != state["vae_sha256"]:
            raise ValueError("Le VAE a changé depuis le meilleur checkpoint conjoint.")
    vae = load_frozen_vae(vae_path, device)
    metrics, curve = evaluate(
        qr, sac, vae, dataset, cache, state["config"]["environment"], collect_curve=True
    )
    report = {"joint_checkpoint_step": state["global_step"], "test_cache": cache.identity, **metrics}
    destination = output / "backtest"
    save_curve(destination / "equity.csv", curve)
    with atomic_file(destination / "metrics.json", "w") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return metrics
