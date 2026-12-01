
from pathlib import Path

import torch
import torch.nn as nn

from .transformers import TroisTransformers




CHECKPOINT_DIR = (
    Path(__file__).resolve().parent / "checkpoints"
)

NOMS = ("short", "medium", "long")




class FusionTransformers(nn.Module):

    def __init__(
        self,
        pretrained=True,
        freeze_transformers=True
    ):
        super().__init__()

        self.freeze_transformers = freeze_transformers

        self.transformers = TroisTransformers()

        if pretrained:
            self.charger_checkpoints()

        # Figer les poids des Transformers si demandé
        if self.freeze_transformers:

            for param in self.transformers.parameters():
                param.requires_grad_(False)

            self.transformers.eval()

        self.fusion = nn.Sequential(
            nn.Linear(384, 128),
            nn.GELU()
        )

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



    def train(self, mode=True):

        super().train(mode)

        if self.freeze_transformers:
            self.transformers.eval()

        return self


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


