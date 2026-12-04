"""Train the existing VAE on training latents and freeze the best model."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import all as core
from . import mlflow_tracker as tracker
from .checkpoint_manager import restore_rng, rng_state, save_torch, writer_lock


class CachedLatents(Dataset):
    def __init__(self, cache):
        self.cache = cache

    def __len__(self):
        return len(self.cache.dataset)

    def __getitem__(self, index):
        return self.cache.latent_at(self.cache.start + index)


def _epoch(model, loader, device, beta, optimizer=None):
    totals = np.zeros(4)
    model.train(optimizer is not None)
    for x in loader:
        x = x.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            if optimizer is None:
                mu, logvar = model.encode(x)
                reconstruction = model.decoder(mu)
            else:
                reconstruction, mu, logvar = model(x)
            reconstruction_loss = (x - reconstruction).square().sum(dim=-1).mean()
            kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=-1).mean()
            loss = core.vae_loss(x, reconstruction, mu, logvar, beta)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        ood_score = model.ood_score(x).mean()
        totals += len(x) * np.array([loss.item(), reconstruction_loss.item(), kl.item(), ood_score.item()])
    names = ("loss", "reconstruction_loss", "kl_loss", "ood_score")
    return dict(zip(names, map(float, totals / len(loader.dataset)), strict=True))


def train_vae(train_cache, validation_cache, output, config, device, *, resume=False):
    train_cache.require_complete()
    validation_cache.require_complete()
    options = config["vae"]
    seed = config["run"]["seed"]
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(
        CachedLatents(train_cache), batch_size=options["batch_size"], shuffle=True, generator=generator
    )
    validation = DataLoader(CachedLatents(validation_cache), batch_size=options["batch_size"])
    model = core.VAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=options["learning_rate"])
    best_loss = float("inf")
    destination = output / "vae" / "best.pt"
    latest = destination.with_name("latest.pt")
    identities = {
        "train_cache": train_cache.identity,
        "validation_cache": validation_cache.identity,
    }
    signature = {"config": config, "device": str(device), **identities}
    with writer_lock(destination.parent):
        start = 1
        run_id = None
        if resume:
            state = torch.load(latest, map_location="cpu", weights_only=False)
            if state["signature"] != signature:
                raise ValueError("La configuration, l'appareil ou les caches du VAE ont changé.")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            generator.set_state(state["generator"])
            best_loss, start, run_id = state["best_loss"], state["epoch"] + 1, state["run_id"]
            restore_rng(state["rng"])
        elif latest.exists() or destination.exists():
            raise FileExistsError("Un entraînement VAE existe déjà. Utiliser --resume ou un autre output.")
        with tracker.run(output, "VAE Training", run_id=run_id) as run:
            def save_progress(epoch):
                save_torch(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch,
                        "best_loss": best_loss,
                        "rng": rng_state(),
                        "generator": generator.get_state(),
                        "signature": signature,
                        "run_id": run.info.run_id,
                    },
                    latest,
                )

            if not resume:
                tracker.log_config(config)
                save_progress(0)
            for epoch in range(start, options["epochs"] + 1):
                train_metrics = _epoch(model, train, device, options["beta"], optimizer)
                validation_metrics = _epoch(model, validation, device, options["beta"])
                tracker.log_metrics("train", train_metrics, epoch)
                tracker.log_metrics("validation", validation_metrics, epoch)
                print(f"VAE {epoch}/{options['epochs']}  train={train_metrics['loss']:.6f}  validation={validation_metrics['loss']:.6f}", flush=True)
                if validation_metrics["loss"] < best_loss:
                    best_loss = validation_metrics["loss"]
                    save_torch(
                        {
                            "model": model.state_dict(),
                            "epoch": epoch,
                            "loss": best_loss,
                            "mlflow_run_id": run.info.run_id,
                            **identities,
                        },
                        destination,
                    )
                save_progress(epoch)
            if not np.isfinite(best_loss):
                raise RuntimeError("Le VAE n'a produit aucune perte de validation finie.")
            tracker.log_artifact(destination, "best")
    return load_frozen_vae(destination, device)


def load_frozen_vae(path, device, *, train_cache=None, validation_cache=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    for name, cache in (("train_cache", train_cache), ("validation_cache", validation_cache)):
        if cache is not None and checkpoint[name] != cache.identity:
            raise ValueError(f"Le VAE ne correspond pas au cache {name}.")
    model = core.VAE().to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval().requires_grad_(False)
