
from pathlib import Path
import sys

import torch
import pandas as pd

from dataset import WINDOW, charger_datasets




KRONOS_PATH = Path(__file__).resolve().parent / "Kronos"

sys.path.insert(0, str(KRONOS_PATH))

from model import Kronos, KronosTokenizer
from model.kronos import (
    calc_time_stamps,
    auto_regressive_inference
)


PRED_LEN = 50

N_SCENARIOS = 20

LATENT_DIM = 512

MAX_CONTEXT = 512


class KronosEncoder:

    # ========================================================
    # 2. CHARGEMENT DU MODELE
    # ========================================================

    def __init__(self, device=None):

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = KronosTokenizer.from_pretrained(
            "NeoQuasar/Kronos-Tokenizer-base"
        ).to(self.device)

        self.model = Kronos.from_pretrained(
            "NeoQuasar/Kronos-small"
        ).to(self.device)

        # Mode evaluation
        self.tokenizer.eval()
        self.model.eval()

        # Geler les poids
        self.tokenizer.requires_grad_(False)
        self.model.requires_grad_(False)


    # ========================================================
    # 3. PREPARATION DES DONNEES
    # ========================================================

    def preparer(self, market, timestamps):

        x = torch.as_tensor(
            market,
            dtype=torch.float32,
            device=self.device
        )

        # Amount estime = Volume x Prix OHLC moyen
        amount = (
            x[:, 4:5] *
            x[:, :4].mean(dim=1, keepdim=True)
        )

        # (256, 5) -> (256, 6)
        x = torch.cat([x, amount], dim=-1)

        # Normalisation utilisee par Kronos
        mean = x.mean(dim=0)

        std = x.std(dim=0, unbiased=False) + 1e-5

        x = ((x - mean) / std).clamp(-5, 5)

        # Dates historiques
        dates = pd.Series(
            pd.to_datetime(timestamps, utc=True)
        ).reset_index(drop=True)

        # Dates futures
        dates_futures = pd.Series(
            pd.date_range(
                start=dates.iloc[-1] + pd.Timedelta(minutes=1),
                periods=PRED_LEN,
                freq="min"
            )
        )

        # Encodage temporel officiel de Kronos
        x_stamp = torch.tensor(
            calc_time_stamps(dates).to_numpy(),
            dtype=torch.float32,
            device=self.device
        )

        y_stamp = torch.tensor(
            calc_time_stamps(dates_futures).to_numpy(),
            dtype=torch.float32,
            device=self.device
        )

        return (
            x.unsqueeze(0),
            x_stamp.unsqueeze(0),
            y_stamp.unsqueeze(0),
            mean,
            std
        )


    # ========================================================
    # 4. EXTRACTION DE LA REPRESENTATION LATENTE
    # ========================================================

    @torch.no_grad()
    def extraire_latent(self, x, x_stamp):

        tokens = self.tokenizer.encode(
            x, half=True
        )

        _, context = self.model.decode_s1(
            tokens[0],
            tokens[1],
            x_stamp
        )

        # Representation de la derniere bougie
        latent = context[0, -1, :]

        return latent


    # ========================================================
    # 5. GENERATION DES SCENARIOS FUTURS
    # ========================================================

    @torch.no_grad()
    def generer_scenarios(
        self, x, x_stamp, y_stamp, mean, std
    ):

        # Repeter le meme historique 20 fois
        x = x.repeat(N_SCENARIOS, 1, 1)

        x_stamp = x_stamp.repeat(
            N_SCENARIOS, 1, 1
        )

        y_stamp = y_stamp.repeat(
            N_SCENARIOS, 1, 1
        )

        predictions = auto_regressive_inference(
            self.tokenizer,
            self.model,
            x,
            x_stamp,
            y_stamp,
            max_context=MAX_CONTEXT,
            pred_len=PRED_LEN,
            clip=5,
            T=1.0,
            top_k=0,
            top_p=0.9,
            sample_count=1,
            verbose=False
        )

        # Conserver uniquement les bougies futures
        scenarios = torch.as_tensor(
            predictions[:, -PRED_LEN:, :],
            dtype=torch.float32,
            device=self.device
        )

        # Denormalisation
        scenarios = scenarios * std + mean

        return scenarios


    # ========================================================
    # 6. ENCODAGE COMPLET
    # ========================================================

    @torch.no_grad()
    def encode(self, market, timestamps):

        x, x_stamp, y_stamp, mean, std = self.preparer(
            market, timestamps
        )

        latent = self.extraire_latent(
            x, x_stamp
        )

        scenarios = self.generer_scenarios(
            x, x_stamp, y_stamp, mean, std
        )

        return latent.cpu(), scenarios.cpu()


# ============================================================
# 7. TEST
# ============================================================

if __name__ == "__main__":

    train, validation, test = charger_datasets()

    sample = train[0]

    encoder = KronosEncoder()

    latent, scenarios = encoder.encode(
        sample["market"],
        sample["timestamps"]
    )

    print("Device :", encoder.device)

    print("Market :", sample["market"].shape)

    print("Latent :", latent.shape)

    print("Scenarios :", scenarios.shape)

    assert latent.shape == (LATENT_DIM,)

    assert scenarios.shape == (
        N_SCENARIOS, PRED_LEN, 6
    )

    assert torch.isfinite(latent).all()

    assert torch.isfinite(scenarios).all()

    print("\nKRONOS ENCODER : OK")
