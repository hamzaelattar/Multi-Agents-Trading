from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import time
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import pandas as pd
from filelock import FileLock
from mlflow.entities import Metric

import torch
from torch.utils.data import DataLoader

from .transformers import M1_CHECKPOINT_DIR, QuatreTransformers
from .dataset_transformers import M1_DATA_PATH, M1_HORIZONS as HORIZONS, charger_datasets_m1


PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = Path(__file__).resolve().parent / "metrics_transformers_m1_60.json"

EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.0001

# Fonction de perte
HUBER_DELTA = 10.0

# Limitation des gradients
MAX_GRAD_NORM = 1.0

# Pour tester rapidement :
# mettre 2 au lieu de None
MAX_TRAIN_BATCHES = 2
MAX_VAL_BATCHES = 2
CHECKPOINT_EVERY_BATCHES = 100
EARLY_STOPPING_PATIENCE = 5

# Dossier pour sauvegarder les modèles
CHECKPOINT_DIR = M1_CHECKPOINT_DIR

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_REPRISE = CHECKPOINT_DIR / "transformers_dernier.pt"



# ============================================================
# 2. ENTRAÎNEMENT D'UN TRANSFORMER
# ============================================================

def entrainer_un_transformer(
    transformer,
    optimizer,
    criterion,
    x,
    target
):

    # Remise à zéro des gradients
    optimizer.zero_grad()

    # Forward
    h, prediction = transformer(x)

    prediction = prediction.squeeze(-1)

    # Calcul de la Loss
    loss = criterion(prediction, target)

    if not torch.isfinite(loss):
        raise ValueError("Loss NaN ou infinie")

    # Backpropagation
    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(
        transformer.parameters(),
        max_norm=MAX_GRAD_NORM
    )

    # Mise à jour Adam
    optimizer.step()

    # Mesure de l'erreur en dollars
    erreur_absolue = (
        prediction.detach() - target
    ).abs().sum().item()

    return loss.item(), erreur_absolue


# ============================================================
# 3. VALIDATION
# ============================================================

@torch.no_grad()
def valider(
    model,
    validation_loader,
    device,
    max_batches=None,
    erreurs_par_bougie=None,
):

    model.eval()

    erreurs = {nom: 0.0 for nom in HORIZONS}

    total_exemples = 0

    for batch_index, (x, targets) in enumerate(
        validation_loader
    ):

        if (
            max_batches is not None
            and batch_index >= max_batches
        ):
            break

        x = x.to(device)

        targets = {
            nom: valeur.to(device)
            for nom, valeur in targets.items()
        }

        # Forward des quatre Transformers
        sorties = model(x)

        for nom in HORIZONS:

            prediction = sorties[
                f"pred_{nom}"
            ].squeeze(-1)

            ecarts = (
                prediction - targets[nom]
            ).abs()
            if erreurs_par_bougie is not None:
                erreurs_par_bougie[nom][total_exemples:total_exemples + x.size(0)] = ecarts.cpu().numpy()
            erreurs[nom] += ecarts.sum().item()

        total_exemples += x.size(0)

    if total_exemples == 0:
        raise ValueError("Validation vide")

    # MAE en dollars
    return {
        nom: erreur / total_exemples
        for nom, erreur in erreurs.items()
    }


# ============================================================
# 4. ENTRAÎNEMENT PRINCIPAL
# ============================================================

def sauvegarder_checkpoint(contenu, chemin):
    temporaire = chemin.with_suffix(".pt.tmp")
    try:
        with temporaire.open("wb") as fichier:
            torch.save(contenu, fichier)
            fichier.flush()
            os.fsync(fichier.fileno())

        # Sous Windows, un lecteur peut bloquer brièvement le remplacement.
        for tentative in range(10):
            try:
                temporaire.replace(chemin)
                break
            except PermissionError as erreur:
                if getattr(erreur, "winerror", None) not in (5, 32, 33) or tentative == 9:
                    raise
                time.sleep(min(0.1 * 2 ** tentative, 2.0))
    finally:
        temporaire.unlink(missing_ok=True)


def enregistrer_metriques(client, progression):
    if progression["metriques"] is None:
        return

    step, timestamp, valeurs = progression["metriques"]

    # Le même timestamp évite les doublons si le step est renvoyé.
    client.log_batch(
        progression["run_id"],
        metrics=[
            Metric(nom, valeur, timestamp, step)
            for nom, valeur in valeurs.items()
        ],
        synchronous=True
    )


def enregistrer_step(progression, model, optimizers, device, client, step, valeurs):
    progression["metriques"] = (
        step, time.time_ns() // 1_000_000, valeurs
    )

    # Garder les métriques dans le checkpoint avant de les envoyer à MLflow.
    sauvegarder_checkpoint({
        "progression": progression,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dicts": {
            nom: optimizer.state_dict()
            for nom, optimizer in optimizers.items()
        },
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": (
            torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        )
    }, CHECKPOINT_REPRISE)

    enregistrer_metriques(client, progression)


def enregistrer_erreurs_par_bougie(test, erreurs_par_bougie, graph_objects):
    donnees = pd.DataFrame({
        "bar_open_time_utc": pd.to_datetime(test.timestamps_ns, unit="ns", utc=True),
        **{f"abs_error_usd_{horizon}min": erreurs_par_bougie[nom]
           for nom, horizon in HORIZONS.items()},
    })
    with TemporaryDirectory() as dossier:
        fichier = Path(dossier) / "erreurs_par_bougie.csv.gz"
        donnees.to_csv(fichier, index=False)
        mlflow.log_artifact(str(fichier), artifact_path="test_par_bougie")

    mois_utc = donnees["bar_open_time_utc"].dt.strftime("%Y-%m")
    for mois, bougies in donnees.groupby(mois_utc, sort=False):
        figure = graph_objects.Figure()
        for horizon in HORIZONS.values():
            figure.add_trace(graph_objects.Scattergl(
                x=bougies["bar_open_time_utc"],
                y=bougies[f"abs_error_usd_{horizon}min"],
                name=f"+{horizon} min",
                mode="markers",
                marker={"size": 4},
                hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>Erreur : %{y:.4f} USD",
            ))
        figure.update_layout(
            title=f"XAUUSD M1 · Erreur absolue par bougie · {mois}",
            xaxis_title="Ouverture de la dernière bougie observée (UTC)",
            yaxis_title="Erreur absolue (USD)",
        )
        mlflow.log_figure(figure, f"test_par_bougie/graphiques/{mois}.html")


def tester_meilleurs_transformers():
    from plotly import graph_objects

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QuatreTransformers()
    epochs = {}
    for nom in HORIZONS:
        chemin = CHECKPOINT_DIR / f"transformer_{nom}_best.pt"
        checkpoint = torch.load(chemin, map_location="cpu", weights_only=True)
        getattr(model, nom).load_state_dict(checkpoint["model_state_dict"])
        epochs[nom] = checkpoint["epoch"]
    model.to(device)

    _, _, test = charger_datasets_m1()
    loader = DataLoader(
        test, batch_size=256, shuffle=False,
        pin_memory=device.type == "cuda",
    )
    print(f"Test sur {len(test):,} fenêtres | Device : {device}", flush=True)
    erreurs_par_bougie = {nom: np.empty(len(test), dtype=np.float32) for nom in HORIZONS}
    scores = valider(model, loader, device, erreurs_par_bougie=erreurs_par_bougie)
    print("\nHorizon | Époque | MAE Transformer (USD) | MAE dernière clôture (USD)")
    t = test.indices
    metriques = {}
    for nom, horizon in HORIZONS.items():
        reference = float(abs(test.close[t + horizon] - test.close[t]).mean())
        metriques[f"test_mae_{nom}"] = scores[nom]
        metriques[f"test_baseline_mae_{nom}"] = reference
        print(f"+{horizon:2d} min | {epochs[nom]:6d} | {scores[nom]:.4f} | {reference:.4f}")

    mlflow.log_params({
        "dataset": str(M1_DATA_PATH),
        "checkpoint_dir": str(CHECKPOINT_DIR),
        "test_windows": len(test),
        **{f"checkpoint_epoch_{nom}": epoch for nom, epoch in epochs.items()},
    })
    mlflow.log_metrics(metriques)
    print("Enregistrement des graphiques par bougie dans MLflow...", flush=True)
    enregistrer_erreurs_par_bougie(test, erreurs_par_bougie, graph_objects)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--nouveau", action="store_true", help="Démarrer un nouveau run")
    mode.add_argument("--test", action="store_true", help="Évaluer les meilleurs checkpoints sur tout le test")
    args = parser.parse_args()
    # MLflow : une exécution commune aux quatre Transformers
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        "sqlite:///" + (PROJECT_ROOT / "mlflow.db").as_posix()
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Quatre_Transformers_M1")

    if args.test:
        with FileLock(str(CHECKPOINT_REPRISE) + ".lock", timeout=0):
            with mlflow.start_run(run_name="test_meilleurs_transformers") as run:
                print("Run MLflow test :", run.info.run_id, flush=True)
                tester_meilleurs_transformers()
        return

    with FileLock(str(CHECKPOINT_REPRISE) + ".lock", timeout=0):
        checkpoint = None
        run_id = None
        client = mlflow.MlflowClient()

        if CHECKPOINT_REPRISE.is_file() and not args.nouveau:
            checkpoint = torch.load(
                CHECKPOINT_REPRISE, map_location="cpu", weights_only=True
            )
            progression = checkpoint["progression"]
            run_id = progression["run_id"]

            if (
                (
                    progression["epoch"] >= progression["parametres"]["epochs"]
                    or progression.get("early_stopped", False)
                )
                and client.get_run(run_id).info.status == "FINISHED"
            ):
                print(f"Entraînement déjà terminé | Run MLflow : {run_id}")
                return

        with mlflow.start_run(run_id=run_id, run_name="short_medium_long_extra_long"):
            entrainement(checkpoint, client)


def entrainement(checkpoint, client):

    torch.manual_seed(42)

    # --------------------------------------------------------
    # A. GPU ou CPU
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    with M1_DATA_PATH.open("rb") as fichier:
        dataset_sha256 = hashlib.file_digest(fichier, "sha256").hexdigest()

    parametres = {
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "huber_delta": HUBER_DELTA,
        "max_grad_norm": MAX_GRAD_NORM,
        "max_train_batches": MAX_TRAIN_BATCHES,
        "max_val_batches": MAX_VAL_BATCHES,
        "optimizer": "Adam",
        "loss": "HuberLoss",
        "normalisation": False,
        "seed": 42,
        "window": 50,
        "n_features": 33,
        **{f"horizon_{nom}": horizon for nom, horizon in HORIZONS.items()},
        "device": str(device),
        "dataset": str(M1_DATA_PATH),
        "dataset_sha256": dataset_sha256
    }

    if checkpoint is not None and checkpoint["progression"]["parametres"] != parametres:
        raise ValueError("Les paramètres ou le dataset ont changé depuis le checkpoint.")

    mlflow.log_params(parametres)

    # Lier le run au fichier de métadonnées DVC, s'il existe.
    # Ce fichier décrit la version enregistrée par DVC.
    dvc_metadata = M1_DATA_PATH.with_name(M1_DATA_PATH.name + ".dvc")
    if dvc_metadata.is_file():
        mlflow.log_artifact(str(dvc_metadata), artifact_path="data_version")

    print("Device :", device)

    if device.type == "cuda":
        print(
            "GPU :",
            torch.cuda.get_device_name(0)
        )

    # --------------------------------------------------------
    # B. Charger les données
    # --------------------------------------------------------

    train, validation, test = charger_datasets_m1()

    mlflow.log_params({
        "train_windows": len(train),
        "validation_windows": len(validation),
        "test_windows": len(test)
    })

    validation_loader = DataLoader(
        validation,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(42)
    )

    print("\nFenêtres Train :", len(train))
    print("Fenêtres Validation :", len(validation))
    print("Fenêtres Test réservées :", len(test))

    # --------------------------------------------------------
    # C. Initialiser les Transformers
    # --------------------------------------------------------

    model = QuatreTransformers().to(device)

    transformers = {nom: getattr(model, nom) for nom in HORIZONS}

    # --------------------------------------------------------
    # D. Quatre optimiseurs indépendants
    # --------------------------------------------------------

    optimizers = {
        nom: torch.optim.Adam(
            transformer.parameters(),
            lr=LEARNING_RATE
        )
        for nom, transformer in transformers.items()
    }

    # --------------------------------------------------------
    # E. Fonction de perte
    # --------------------------------------------------------

    criterion = torch.nn.HuberLoss(
        delta=HUBER_DELTA
    )

    # Meilleure MAE de validation par Transformer
    meilleurs_scores = {nom: float("inf") for nom in HORIZONS}

    progression = {
        "parametres": parametres,
        "run_id": mlflow.active_run().info.run_id,
        "epoch": 0,
        "step": 0,
        "train": None,
        "meilleurs_scores": meilleurs_scores,
        "epochs_sans_amelioration": 0,
        "early_stopped": False,
        "metriques": None
    }

    if checkpoint is not None:
        progression = checkpoint["progression"]
        meilleurs_scores = progression["meilleurs_scores"]
        model.load_state_dict(checkpoint.pop("model_state_dict"))

        etats_optimizers = checkpoint.pop("optimizer_state_dicts")
        for nom, optimizer in optimizers.items():
            optimizer.load_state_dict(etats_optimizers.pop(nom))

        torch.set_rng_state(checkpoint["rng_cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["rng_cuda"], device)

        enregistrer_metriques(client, progression)
        print(f"Reprise après le step {progression['step']}")

    print("\n=== CONFIGURATION ===")
    print("Epochs :", EPOCHS)
    print("Batch size :", BATCH_SIZE)
    print("Learning rate :", LEARNING_RATE)
    print("Loss : HuberLoss")
    print("Normalisation : NON")
    print("Optimiseurs : 4 Adam indépendants")

    # ========================================================
    # F. BOUCLE DES EPOCHS
    # ========================================================

    for epoch in range(progression["epoch"], EPOCHS):
        if progression.get("early_stopped", False):
            break

        model.train()

        pertes = {nom: 0.0 for nom in HORIZONS}

        erreurs_train = {nom: 0.0 for nom in HORIZONS}

        total_exemples = 0
        nombre_batches = 0

        if progression["train"] is not None:
            pertes, erreurs_train, total_exemples, nombre_batches = progression["train"]

        print(
            f"\n========== EPOCH "
            f"{epoch + 1}/{EPOCHS} =========="
        )

        # ----------------------------------------------------
        # G. Parcourir les batchs
        # ----------------------------------------------------

        # Recréer le même ordre de batchs pour cette époque.
        indices = torch.randperm(
            len(train), generator=torch.Generator().manual_seed(42 + epoch)
        ).tolist()

        train_loader = DataLoader(
            train,
            batch_size=BATCH_SIZE,
            sampler=indices[nombre_batches * BATCH_SIZE:],
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            generator=torch.Generator().manual_seed(42)
        )

        for batch_index, (x, targets) in enumerate(train_loader, start=nombre_batches):

            if (
                MAX_TRAIN_BATCHES is not None
                and batch_index >= MAX_TRAIN_BATCHES
            ):
                break

            # Envoyer les données vers GPU
            x = x.to(device)

            targets = {
                nom: valeur.to(device)
                for nom, valeur in targets.items()
            }

            # ------------------------------------------------
            # H. Quatre backpropagations indépendantes
            # ------------------------------------------------

            metriques_batch = {}
            for nom in HORIZONS:

                transformer = transformers[nom]
                optimizer = optimizers[nom]

                loss, erreur = entrainer_un_transformer(
                    transformer=transformer,
                    optimizer=optimizer,
                    criterion=criterion,
                    x=x,
                    target=targets[nom]
                )

                pertes[nom] += loss * x.size(0)
                erreurs_train[nom] += erreur
                metriques_batch[f"batch_loss_{nom}"] = loss
                metriques_batch[f"batch_mae_{nom}"] = erreur / x.size(0)

            total_exemples += x.size(0)
            nombre_batches += 1

            progression["step"] += 1
            progression["train"] = (
                pertes, erreurs_train, total_exemples, nombre_batches
            )
            if progression["step"] % CHECKPOINT_EVERY_BATCHES == 0:
                enregistrer_step(
                    progression, model, optimizers, device, client,
                    progression["step"], metriques_batch
                )

            # Affichage de la progression
            if nombre_batches % 100 == 0:

                pertes_formatees = " | ".join(
                    f"{nom} : {pertes[nom] / total_exemples:.4f}" for nom in HORIZONS
                )
                print(f"Batch {nombre_batches} | {pertes_formatees}")

        if total_exemples == 0:
            raise ValueError("Aucun batch d'entraînement")

        # ----------------------------------------------------
        # I. Calcul des métriques Train
        # ----------------------------------------------------

        print("\n=== TRAIN ===")

        metriques_epoch = {}
        for nom in HORIZONS:

            loss_moyenne = (
                pertes[nom] / total_exemples
            )

            mae_train = (
                erreurs_train[nom] / total_exemples
            )

            metriques_epoch[f"train_loss_{nom}"] = loss_moyenne
            metriques_epoch[f"train_mae_{nom}"] = mae_train

            print(
                f"{nom.upper()} | "
                f"Loss : {loss_moyenne:.4f} | "
                f"MAE : {mae_train:.2f} $"
            )

        # ----------------------------------------------------
        # J. Validation après chaque epoch
        # ----------------------------------------------------

        scores_validation = valider(
            model,
            validation_loader,
            device,
            max_batches=MAX_VAL_BATCHES,
        )

        print("\n=== VALIDATION ===")

        amelioration = False
        for nom, mae in scores_validation.items():

            if not math.isfinite(mae):
                raise ValueError(f"MAE de validation non finie : {nom}")

            metriques_epoch[f"val_mae_{nom}"] = mae

            print(
                f"{nom.upper()} | MAE : {mae:.2f} $"
            )


            if mae < meilleurs_scores[nom]:

                meilleurs_scores[nom] = mae
                amelioration = True

                checkpoint_path = (
                    CHECKPOINT_DIR
                    / f"transformer_{nom}_best.pt"
                )

                sauvegarder_checkpoint(
                    {
                        "epoch": epoch + 1,
                        "horizon": HORIZONS[nom],
                        "model_state_dict":
                            transformers[nom].state_dict(),
                        "optimizer_state_dict":
                            optimizers[nom].state_dict(),
                        "validation_mae": mae,
                        "window": 50,
                        "n_features": 33
                    },
                    checkpoint_path
                )

                print(
                    f"Meilleur modèle {nom} sauvegardé : "
                    f"{checkpoint_path}"
                )

        sans_amelioration = (
            0 if amelioration else progression.get("epochs_sans_amelioration", 0) + 1
        )
        progression["epochs_sans_amelioration"] = sans_amelioration
        progression["early_stopped"] = sans_amelioration >= EARLY_STOPPING_PATIENCE
        metriques_epoch["epochs_sans_amelioration"] = sans_amelioration
        print(f"Époques sans amélioration : {sans_amelioration}/{EARLY_STOPPING_PATIENCE}")

        if epoch + 1 == EPOCHS or progression["early_stopped"]:
            metriques_epoch.update({
                f"best_val_mae_{nom}": score
                for nom, score in meilleurs_scores.items()
            })

        progression["epoch"] = epoch + 1
        progression["train"] = None
        enregistrer_step(
            progression, model, optimizers, device, client,
            epoch + 1, metriques_epoch
        )
        if progression["early_stopped"]:
            print(f"Arrêt anticipé après l'époque {epoch + 1}.")
            break

    # ========================================================
    # L. FIN DE L'ENTRAÎNEMENT
    # ========================================================

    print("\n=================================")
    print("ENTRAÎNEMENT TERMINÉ")
    print("=================================")

    print("\nMeilleurs résultats de validation :")

    for nom, score in meilleurs_scores.items():

        print(
            f"{nom.upper()} : {score:.2f} $"
        )

    # Métriques finales : lisibles par DVC et MLflow
    metriques = {
        f"best_val_mae_{nom}": score
        for nom, score in meilleurs_scores.items()
    }

    METRICS_PATH.write_text(
        json.dumps(metriques, indent=4) + "\n",
        encoding="utf-8"
    )

    mlflow.log_artifact(str(METRICS_PATH), artifact_path="metrics")

    # Envoyer les quatre meilleurs checkpoints (pas un fichier par epoch).
    for nom in HORIZONS:
        checkpoint_path = CHECKPOINT_DIR / f"transformer_{nom}_best.pt"
        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")

    print(
        "\nModèles sauvegardés dans :",
        CHECKPOINT_DIR
    )


if __name__ == "__main__":
    main()
