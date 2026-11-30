
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "Data_binance"
    / "DataBinance2025_2026.csv"
)

WINDOW = 50
N_FEATURES = 33

HORIZONS = {
    "short": 5,
    "medium": 15,
    "long": 30
}


# ============================================================
# 2. COLONNES EXACTES DU DATASET
# ============================================================

CSV_COLUMNS = [
    "timestamp",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "sma_5",
    "sma_10",
    "sma_20",
    "sma_50",
    "ema_5",
    "ema_10",
    "ema_20",
    "ema_50",
    "rsi_7",
    "rsi_14",
    "macd_5_13_4",
    "macd_signal_5_13_4",
    "macd_hist_5_13_4",
    "macd_5_26_4",
    "macd_signal_5_26_4",
    "macd_hist_5_26_4",
    "stoch_k_9_3",
    "stoch_d_9_3",
    "stoch_k_14_3",
    "stoch_d_14_3",
    "cci_14",
    "atr_7",
    "atr_14",
    "bb_upper_20_2",
    "bb_middle_20_2",
    "bb_lower_20_2",
    "obv_diff_10",
    "obv_diff_20"
]

# Exclure timestamp et symbol des entrées Transformer
FEATURE_COLUMNS = CSV_COLUMNS[2:]

assert len(CSV_COLUMNS) == 35
assert len(FEATURE_COLUMNS) == N_FEATURES


# ============================================================
# 3. DATASET PYTORCH
# ============================================================

class DatasetTransformers(Dataset):

    def __init__(self, features, close, debut, fin):

        self.features = features
        self.close = close

        # Les 50 bougies historiques et les cibles
        # futures doivent rester dans cette période.
        self.indices = np.arange(
            debut + WINDOW - 1,
            fin - max(HORIZONS.values())
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        # Dernière bougie disponible
        t = int(self.indices[index])

        # 50 bougies x 33 features
        # Aucune normalisation
        x = self.features[
            t - WINDOW + 1:t + 1
        ]

        # Prix futurs réels (Close)
        # Aucun calcul de rendement
        targets = {
            "short": self.close[t + 5],
            "medium": self.close[t + 15],
            "long": self.close[t + 30]
        }

        return (
            torch.tensor(x, dtype=torch.float32),
            {
                nom: torch.tensor(
                    prix, dtype=torch.float32
                )
                for nom, prix in targets.items()
            }
        )


def charger_datasets():

    # B. Charger le CSV
    df = pd.read_csv(DATA_PATH)

    print("Bougies initiales :", len(df))
    print("Colonnes détectées :", len(df.columns))

    # Vérifier les 35 colonnes et leur ordre
    if df.columns.tolist() != CSV_COLUMNS:
        raise ValueError(
            "Les colonnes du CSV ne correspondent "
            "pas aux 35 colonnes attendues."
        )

    print("Structure des 35 colonnes : OK")

    # C. Vérifier l'ordre chronologique
    if df["timestamp"].isna().any():
        raise ValueError(
            "Des timestamps sont manquants."
        )

    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError(
            "Les timestamps ne sont pas triés."
        )

    if df["timestamp"].duplicated().any():
        raise ValueError(
            "Des timestamps sont dupliqués."
        )

    print("Ordre chronologique : OK")

    # D. Supprimer les 49 premières lignes
    # car certains indicateurs sont incomplets
    df = df.iloc[49:].reset_index(drop=True)

    print("Bougies après nettoyage :", len(df))

    # E. Lire exactement les 33 features
    print("\n=== FEATURES UTILISÉES ===")

    for i, colonne in enumerate(FEATURE_COLUMNS, 1):
        print(f"{i}. {colonne}")

    # F. Conserver les valeurs originales
    features = df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    # G. Prix de clôture originaux
    close = df["close"].to_numpy(
        dtype=np.float64
    )

    # H. Vérifier les données
    if not np.isfinite(features).all():
        raise ValueError(
            "Features contenant NaN ou infini."
        )

    if not np.isfinite(close).all():
        raise ValueError(
            "Close contient NaN ou infini."
        )

    if (close <= 0).any():
        raise ValueError(
            "Prix Close invalide."
        )

    print("\n=== VÉRIFICATION ===")
    print("Données : OK")
    print("Features :", features.shape)
    print("Normalisation : NON")
    print("Cibles : PRIX FUTURS")

    # I. Découpage chronologique
    n = len(df)

    fin_train = int(n * 0.70)
    fin_validation = int(n * 0.80)

    print("\n=== DÉCOUPAGE ===")
    print("Train : 70 %")
    print("Validation : 10 %")
    print("Test : 20 %")

    # J. Construire les datasets
    train = DatasetTransformers(
        features, close, 0, fin_train
    )

    validation = DatasetTransformers(
        features, close, fin_train, fin_validation
    )

    test = DatasetTransformers(
        features, close, fin_validation, n
    )

    if min(len(train), len(validation), len(test)) <= 0:
        raise ValueError(
            "Une période contient trop peu de bougies."
        )

    return train, validation, test


# ============================================================
# 5. TEST
# ============================================================

if __name__ == "__main__":

    train, validation, test = charger_datasets()

    print("\n=== NOMBRE DE FENÊTRES ===")
    print("Train :", len(train))
    print("Validation :", len(validation))
    print("Test :", len(test))

    # Première fenêtre
    x, targets = train[0]

    print("\n=== ENTRÉE TRANSFORMER ===")
    print("Shape :", x.shape)

    print("\nPremière bougie :")
    print(x[0])

    print("\nDernière bougie :")
    print(x[-1])

    # Prix futurs
    print("\n=== PRIX FUTURS RÉELS ===")

    for nom, prix in targets.items():
        print(f"{nom} : {prix.item():.2f} $")

    # Tester un batch
    loader = DataLoader(
        train,
        batch_size=32,
        shuffle=True
    )

    x_batch, y_batch = next(iter(loader))

    print("\n=== BATCH ===")

    print("X :", x_batch.shape)

    for nom, valeurs in y_batch.items():
        print(nom, ":", valeurs.shape)

    print("\nDATASET PRÊT POUR LES TRANSFORMERS !")
