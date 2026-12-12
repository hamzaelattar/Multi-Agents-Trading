
from pathlib import Path

import torch
import torch.nn as nn

from .transformers import M1_CHECKPOINT_DIR, QuatreTransformers, TroisTransformers




CHECKPOINT_DIR = (
    Path(__file__).resolve().parent / "checkpoints"
)

NOMS = ("short", "medium", "long")




class FusionTransformers(nn.Module):

    def __init__(
        self,
        pretrained=True,
        freeze_transformers=True,
        inclure_horizon_60=False,
        checkpoint_dir=None,
    ):
        super().__init__()

        self.freeze_transformers = freeze_transformers

        self.noms = (*NOMS, "extra_long") if inclure_horizon_60 else NOMS
        dossier_par_defaut = M1_CHECKPOINT_DIR if inclure_horizon_60 else CHECKPOINT_DIR
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else dossier_par_defaut
        self.transformers = QuatreTransformers() if inclure_horizon_60 else TroisTransformers()

        if pretrained:
            self.charger_checkpoints()

        # Figer les poids des Transformers si demandé
        if self.freeze_transformers:

            for param in self.transformers.parameters():
                param.requires_grad_(False)

            self.transformers.eval()

        self.fusion = nn.Sequential(
            nn.Linear(128 * len(self.noms), 128),
            nn.GELU()
        )

    def charger_checkpoints(self):

        for nom in self.noms:

            chemin = (
                self.checkpoint_dir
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

        # Exécuter les Transformers
        if self.freeze_transformers:

            with torch.no_grad():
                sorties = self.transformers(x)

        else:
            sorties = self.transformers(x)

        h_concat = torch.cat([sorties[f"h_{nom}"] for nom in self.noms], dim=-1)
        return self.fusion(h_concat)


