
import torch
import torch.nn as nn


class VAE(nn.Module):

    def __init__(self, input_dim=512, latent_dim=32):

        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU()
        )

        # Mean et Log Variance
        self.mu = nn.Linear(128, latent_dim)

        self.logvar = nn.Linear(128, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, input_dim)
        )


    def encode(self, x):

        h = self.encoder(x)

        mu = self.mu(h)

        logvar = self.logvar(h).clamp(-10, 10)

        return mu, logvar


    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)

        epsilon = torch.randn_like(std)

        z = mu + epsilon * std

        return z


    def forward(self, x):

        mu, logvar = self.encode(x)

        z = self.reparameterize(mu, logvar)

        reconstruction = self.decoder(z)

        return reconstruction, mu, logvar


    @torch.no_grad()
    def ood_score(self, x):

        mu, _ = self.encode(x)

        reconstruction = self.decoder(mu)

        score = (
            (x - reconstruction).square().mean(dim=-1)
        )

        return score


# ============================================================
# LOSS FUNCTION
# ============================================================

def vae_loss(x, reconstruction, mu, logvar, beta=1.0):

    reconstruction_loss = (
        (x - reconstruction).square().sum(dim=-1).mean()
    )

    kl_loss = -0.5 * (
        1 + logvar - mu.square() - logvar.exp()
    ).sum(dim=-1).mean()

    return reconstruction_loss + beta * kl_loss


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    model = VAE()

    x = torch.randn(2, 512)

    reconstruction, mu, logvar = model(x)

    loss = vae_loss(
        x, reconstruction, mu, logvar
    )

    loss.backward()

    model.eval()

    score = model.ood_score(x)

    print("Input :", x.shape)

    print("Mu :", mu.shape)

    print("Logvar :", logvar.shape)

    print("Reconstruction :", reconstruction.shape)

    print("Loss :", loss.item())

    print("OOD Score :", score)

    assert reconstruction.shape == (2, 512)

    assert mu.shape == (2, 32)

    assert score.shape == (2,)

    assert torch.isfinite(score).all()

    print("\nVAE : OK")
