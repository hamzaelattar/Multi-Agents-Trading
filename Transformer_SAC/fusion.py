
from pathlib import Path

import torch
import torch.nn as nn

from .transformers import TroisTransformers


# ============================================================
# 1. CONFIGURATION
# ============================================================

CHECKPOINT_DIR = (
    Path(__file__).resolve().parent / "checkpoints"
)

NOMS = ("short", "medium", "long")


# ============================================================
# 2. FUSION DES TROIS TRANSFORMERS
# ============================================================

class FusionTransformers(nn.Module):

    def __init__(
        self,
        pretrained=False,
        freeze_transformers=True
    ):
        super().__init__()

        self.freeze_transformers = freeze_transformers

        # Créer les trois Transformers indépendants
        self.transformers = TroisTransformers()

        # Charger les poids préentraînés si demandé
        if pretrained:
            self.charger_checkpoints()

        # Figer les poids des Transformers si demandé
        if self.freeze_transformers:

            for param in self.transformers.parameters():
                param.requires_grad_(False)

            self.transformers.eval()

        # Fusion des 3 représentations
        # 128 + 128 + 128 = 384
        self.fusion = nn.Sequential(
            nn.Linear(384, 128),
            nn.GELU()
        )

    # --------------------------------------------------------
    # CHARGER LES TROIS MODÈLES ENTRAÎNÉS
    # --------------------------------------------------------

    def charger_checkpoints(self):

        for nom in NOMS:

            chemin = (
                CHECKPOINT_DIR
                / f"transformer_{nom}_best.pt"
            )

            if not chemin.is_file():
                raise FileNotFoundError(
                    f"Checkpoint introuvable : {chemin}"
                )

            checkpoint = torch.load(
                chemin,
                map_location="cpu",
                weights_only=True
            )

            transformer = getattr(
                self.transformers, nom
            )

            transformer.load_state_dict(
                checkpoint["model_state_dict"]
            )

            print(f"Transformer {nom} chargé : {chemin}")

    # --------------------------------------------------------
    # GARDER LES TRANSFORMERS FIGÉS EN MODE EVAL
    # --------------------------------------------------------

    def train(self, mode=True):

        super().train(mode)

        if self.freeze_transformers:
            self.transformers.eval()

        return self

    # --------------------------------------------------------
    # FORWARD
    # --------------------------------------------------------

    def forward(self, x):

        # x : (batch, 50, 33)

        if x.ndim != 3 or x.shape[1:] != (50, 33):
            raise ValueError(
                "Entrée attendue : (batch, 50, 33)"
            )

        # Exécuter les trois Transformers
        if self.freeze_transformers:

            with torch.no_grad():
                sorties = self.transformers(x)

        else:
            sorties = self.transformers(x)

        # Récupérer les 3 représentations cachées
        h_short = sorties["h_short"]
        h_medium = sorties["h_medium"]
        h_long = sorties["h_long"]

        # Concaténation : (batch, 384)
        h_concat = torch.cat(
            [h_short, h_medium, h_long],
            dim=-1
        )

        # Fusion : 384 -> 128 avec GELU
        h_fusion = self.fusion(h_concat)

        return h_fusion


# ============================================================
# 3. TEST
# ============================================================

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device :", device)

    # Test des dimensions uniquement
    # pretrained=False : poids initialisés aléatoirement
    model = FusionTransformers(
        pretrained=False,
        freeze_transformers=True
    ).to(device)

    model.eval()

    # Deux exemples de 50 bougies et 33 features
    x = torch.randn(
        2, 50, 33,
        device=device
    )

    # Forward
    with torch.no_grad():
        h_fusion = model(x)

    print("\n=== TEST FUSION ===")
    print("Entrée :", x.shape)
    print("H_fusion :", h_fusion.shape)

    assert h_fusion.shape == (2, 128)

    print("\nFusion : OK")
