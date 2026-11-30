
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .transformers import TroisTransformers
from .dataset_transformers import charger_datasets


# ============================================================
# 1. CONFIGURATION
# ============================================================

EPOCHS = 1
BATCH_SIZE = 32
LEARNING_RATE = 0.0001

# Fonction de perte
HUBER_DELTA = 10.0

# Limitation des gradients
MAX_GRAD_NORM = 1.0

# Pour tester rapidement :
# mettre 2 au lieu de None
MAX_TRAIN_BATCHES = 2
MAX_VAL_BATCHES = 2

# Dossier pour sauvegarder les modèles
CHECKPOINT_DIR = (
    Path(__file__).resolve().parent / "checkpoints"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

HORIZONS = {
    "short": 5,
    "medium": 15,
    "long": 30
}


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
    device
):

    model.eval()

    erreurs = {
        "short": 0.0,
        "medium": 0.0,
        "long": 0.0
    }

    total_exemples = 0

    for batch_index, (x, targets) in enumerate(
        validation_loader
    ):

        if (
            MAX_VAL_BATCHES is not None
            and batch_index >= MAX_VAL_BATCHES
        ):
            break

        x = x.to(device)

        targets = {
            nom: valeur.to(device)
            for nom, valeur in targets.items()
        }

        # Forward des trois Transformers
        sorties = model(x)

        for nom in HORIZONS:

            prediction = sorties[
                f"pred_{nom}"
            ].squeeze(-1)

            erreur = (
                prediction - targets[nom]
            ).abs().sum().item()

            erreurs[nom] += erreur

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

def main():

    torch.manual_seed(42)

    # --------------------------------------------------------
    # A. GPU ou CPU
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device :", device)

    if device.type == "cuda":
        print(
            "GPU :",
            torch.cuda.get_device_name(0)
        )

    # --------------------------------------------------------
    # B. Charger les données
    # --------------------------------------------------------

    train, validation, test = charger_datasets()

    train_loader = DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    validation_loader = DataLoader(
        validation,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print("\nFenêtres Train :", len(train))
    print("Fenêtres Validation :", len(validation))
    print("Fenêtres Test réservées :", len(test))

    # --------------------------------------------------------
    # C. Initialiser les Transformers
    # --------------------------------------------------------

    model = TroisTransformers().to(device)

    transformers = {
        "short": model.short,
        "medium": model.medium,
        "long": model.long
    }

    # --------------------------------------------------------
    # D. Trois optimiseurs indépendants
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
    meilleurs_scores = {
        "short": float("inf"),
        "medium": float("inf"),
        "long": float("inf")
    }

    print("\n=== CONFIGURATION ===")
    print("Epochs :", EPOCHS)
    print("Batch size :", BATCH_SIZE)
    print("Learning rate :", LEARNING_RATE)
    print("Loss : HuberLoss")
    print("Normalisation : NON")
    print("Optimiseurs : 3 Adam indépendants")

    # ========================================================
    # F. BOUCLE DES EPOCHS
    # ========================================================

    for epoch in range(EPOCHS):

        model.train()

        pertes = {
            "short": 0.0,
            "medium": 0.0,
            "long": 0.0
        }

        erreurs_train = {
            "short": 0.0,
            "medium": 0.0,
            "long": 0.0
        }

        total_exemples = 0
        nombre_batches = 0

        print(
            f"\n========== EPOCH "
            f"{epoch + 1}/{EPOCHS} =========="
        )

        # ----------------------------------------------------
        # G. Parcourir les batchs
        # ----------------------------------------------------

        for batch_index, (x, targets) in enumerate(
            train_loader
        ):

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
            # H. Trois backpropagations indépendantes
            # ------------------------------------------------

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

            total_exemples += x.size(0)
            nombre_batches += 1

            # Affichage de la progression
            if nombre_batches % 100 == 0:

                print(
                    f"Batch {nombre_batches} | "
                    f"Short : {pertes['short'] / total_exemples:.4f} | "
                    f"Medium : {pertes['medium'] / total_exemples:.4f} | "
                    f"Long : {pertes['long'] / total_exemples:.4f}"
                )

        if total_exemples == 0:
            raise ValueError("Aucun batch d'entraînement")

        # ----------------------------------------------------
        # I. Calcul des métriques Train
        # ----------------------------------------------------

        print("\n=== TRAIN ===")

        for nom in HORIZONS:

            loss_moyenne = (
                pertes[nom] / total_exemples
            )

            mae_train = (
                erreurs_train[nom] / total_exemples
            )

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
            device
        )

        print("\n=== VALIDATION ===")

        for nom, mae in scores_validation.items():

            print(
                f"{nom.upper()} | MAE : {mae:.2f} $"
            )

            # -----------------------------------------------
            # K. Sauvegarder le meilleur Transformer
            # -----------------------------------------------

            if mae < meilleurs_scores[nom]:

                meilleurs_scores[nom] = mae

                checkpoint_path = (
                    CHECKPOINT_DIR
                    / f"transformer_{nom}_best.pt"
                )

                torch.save(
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

    print(
        "\nModèles sauvegardés dans :",
        CHECKPOINT_DIR
    )


if __name__ == "__main__":
    main()
