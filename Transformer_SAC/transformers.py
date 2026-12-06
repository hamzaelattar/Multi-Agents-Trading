
from pathlib import Path

import torch
import torch.nn as nn
from .TransformerArchitecture import TransformerArchitecture

M1_CHECKPOINT_DIR = Path(__file__).resolve().parent / 'checkpoints' / 'm1_60'

class TroisTransformers(nn.Module):

    def __init__(self):
        super().__init__()

        # Transformer Short : horizon +5 bougies
        self.short = TransformerArchitecture()

        # Transformer Medium : horizon +15 bougies
        self.medium = TransformerArchitecture()

        # Transformer Long : horizon +30 bougies
        self.long = TransformerArchitecture()

    def forward(self, x):

        # Entrée : (batch, 50, 33)

        # 1. Transformer Short
        h_short, pred_short = self.short(x)

        # 2. Transformer Medium
        h_medium, pred_medium = self.medium(x)

        # 3. Transformer Long
        h_long, pred_long = self.long(x)

        # Retourner les représentations et les prédictions
        return {
            "h_short": h_short,
            "h_medium": h_medium,
            "h_long": h_long,

            "pred_short": pred_short,
            "pred_medium": pred_medium,
            "pred_long": pred_long
        }


class QuatreTransformers(TroisTransformers):
    def __init__(self):
        super().__init__()
        self.extra_long = TransformerArchitecture()

    def forward(self, x):
        sorties = super().forward(x)
        sorties["h_extra_long"], sorties["pred_extra_long"] = self.extra_long(x)
        return sorties


if __name__ == "__main__":

    # Initialiser les quatre Transformers
    model = QuatreTransformers()
    model.eval()

    # 2 exemples fictifs de 50 bougies avec 33 features
    x = torch.randn(2, 50, 33)

    # Désactiver les gradients pour le test
    with torch.no_grad():
        sorties = model(x)

    # Afficher les dimensions des sorties
    for nom, valeur in sorties.items():
        print(nom, ":", valeur.shape)
