import torch
import torch.nn as nn


class PositionEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder chaque position : valeur en dollars et prix d'achat
        self.phi = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

    def forward(self, positions_batch):

        encoded_batch = []

        for positions in positions_batch:

            # Aucune position ouverte
            if positions.shape[0] == 0:
                encoded = positions.new_zeros(32)
            else:
                # Encoder les positions puis les regrouper
                encoded = self.phi(positions).sum(dim=0)

            encoded_batch.append(encoded)

        return torch.stack(encoded_batch, dim=0)
