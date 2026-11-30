
import torch
import torch.nn as nn


class TransformerArchitecture(nn.Module):

    def __init__(self):
        super().__init__()

        # 1. Embedding : 33 features -> 512 dimensions
        self.embedding = nn.Linear(33, 512)

        # 2. Position Embedding : 50 positions, 512 dimensions
        self.position_embedding = nn.Embedding(50, 512)

        # 3. Couche Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=4,
            dim_feedforward=2048,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        # 4. Deux couches Transformer
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=2,
            enable_nested_tensor=False
        )

        # 5. ATTENTION POOLING (nouveau)
        self.attention_pooling = nn.Linear(512, 1)

        # 6. Projection : 512 -> 128
        self.projection = nn.Linear(512, 128)

        # 7. Prédiction du rendement à +5 bougies
        self.prediction = nn.Linear(128, 1)

    def forward(self, x, retourner_poids=False):


        # Embedding
        x = self.embedding(x)

        # Position Embedding
        positions = torch.arange(50, device=x.device)
        x = x + self.position_embedding(positions)

        # Deux couches Transformer
        x = self.transformer(x)

        # Un score pour chacune des 50 bougies
        scores = self.attention_pooling(x)

        # Transformer les scores en poids
        poids = torch.softmax(scores, dim=1)

        x = (x * poids).sum(dim=1)

        # Représentation H_short
        h_short = self.projection(x)

        # Prédiction
        rendement = self.prediction(h_short)

        if retourner_poids:
            return h_short, rendement, poids

        return h_short, rendement


if __name__ == "__main__":

    model = TransformerArchitecture()
    model.eval()

    # Deux exemples fictifs de 50 bougies
    x = torch.randn(2, 50, 33)

    with torch.no_grad():
        h_short, rendement, poids = model(
            x, retourner_poids=True
        )

    print("H_short :", h_short.shape)
    print("Rendement :", rendement.shape)
    print("Poids Attention :", poids.shape)

    # Vérifier que les poids totalisent 1
    print("Somme des poids :", poids[0].sum().item())

    # Afficher les poids des 5 premières bougies
    print("Poids des 5 premières bougies :")
    print(poids[0, :5, 0])
