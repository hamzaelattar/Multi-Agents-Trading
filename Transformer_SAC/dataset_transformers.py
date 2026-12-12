
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader



DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "Data_binance"
    / "DataBinance2025_2026.csv"
)
M1_DATA_PATH = DATA_PATH.with_name("model_33_M1_depuis_2010.csv")

WINDOW = 50
N_FEATURES = 33

HORIZONS = {
    "short": 5,
    "medium": 15,
    "long": 30
}


M1_HORIZONS = {**HORIZONS, 'extra_long': 60}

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



class DatasetTransformers(Dataset):

    def __init__(self, features, close, debut, fin, horizons=HORIZONS):

        self.features = features
        self.close = close
        self.horizons = horizons

        # Les 50 bougies historiques et les cibles
        # futures doivent rester dans cette période.
        self.indices = np.arange(
            debut + WINDOW - 1,
            fin - max(horizons.values())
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
            nom: self.close[t + horizon]
            for nom, horizon in self.horizons.items()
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


def charger_datasets_m1(chemin=M1_DATA_PATH):
    colonnes_m1 = [
        "symbol", "bar_open_time", "bar_close_time", "available_at",
        *FEATURE_COLUMNS, "timeframe",
    ]
    if pd.read_csv(chemin, nrows=0).columns.tolist() != colonnes_m1:
        raise ValueError("Les colonnes du CSV ne correspondent pas au format M1 attendu.")

    features_par_bloc = []
    close_par_bloc = []
    timestamps_par_bloc = []
    symboles = set()
    for bloc in pd.read_csv(
        chemin,
        usecols=["symbol", "bar_open_time", "timeframe", *FEATURE_COLUMNS],
        dtype={nom: np.float32 for nom in FEATURE_COLUMNS if nom != "close"},
        chunksize=250_000,
    ):
        if not bloc["timeframe"].eq("M1").all() or bloc["symbol"].isna().any():
            raise ValueError("Chaque ligne doit contenir un symbole et une bougie M1.")
        symboles.update(bloc["symbol"].unique())
        timestamps = pd.to_datetime(
            bloc["bar_open_time"], format="%Y-%m-%d %H:%M:%S.%fZ", utc=True
        )
        if timestamps.isna().any():
            raise ValueError("Des timestamps M1 sont manquants.")
        timestamps_par_bloc.append(timestamps.to_numpy(dtype="datetime64[ns]").view(np.int64))
        close_par_bloc.append(bloc["close"].to_numpy(dtype=np.float64, copy=True))
        features_par_bloc.append(
            bloc[FEATURE_COLUMNS].to_numpy(dtype=np.float32, copy=True)
        )

    if len(symboles) != 1:
        raise ValueError("Le CSV M1 doit contenir exactement un symbole.")
    features = np.concatenate(features_par_bloc)
    features_par_bloc.clear()
    close = np.concatenate(close_par_bloc)
    timestamps = np.concatenate(timestamps_par_bloc)
    ecarts = np.diff(timestamps)
    minute_ns = 60_000_000_000
    if np.any(ecarts <= 0) or np.any(timestamps % minute_ns):
        raise ValueError("Les timestamps doivent être uniques, triés et alignés à la minute.")

    lignes_invalides = ~np.isfinite(features).all(axis=1)
    close_valide = np.isfinite(close) & (close > 0)
    lignes_invalides |= ~close_valide
    invalides_cumules = np.empty(len(close) + 1, dtype=np.int64)
    invalides_cumules[0] = 0
    np.cumsum(lignes_invalides, out=invalides_cumules[1:])

    fin_train = int(len(close) * 0.70)
    fin_validation = int(len(close) * 0.80)
    datasets = []
    horizon_max = max(M1_HORIZONS.values())
    for debut, fin in ((0, fin_train), (fin_train, fin_validation), (fin_validation, len(close))):
        dataset = DatasetTransformers(features, close, debut, fin, horizons=M1_HORIZONS)
        indices = dataset.indices
        debut_fenetre = indices - WINDOW + 1
        historique_valide = invalides_cumules[indices + 1] == invalides_cumules[debut_fenetre]
        duree = timestamps[indices + horizon_max] - timestamps[debut_fenetre]
        continu = duree == (WINDOW - 1 + horizon_max) * minute_ns
        cibles_valides = np.logical_and.reduce([
            close_valide[indices + horizon] for horizon in M1_HORIZONS.values()
        ])
        dataset.indices = indices[historique_valide & continu & cibles_valides]
        dataset.bar_open_times_ns = timestamps
        if not len(dataset):
            raise ValueError("Une période ne contient aucune fenêtre M1 exploitable.")
        datasets.append(dataset)

    datasets[-1].timestamps_ns = timestamps[datasets[-1].indices]
    print(f"Bougies M1 lues : {len(close):,} | Bougies incomplètes ou invalides : {lignes_invalides.sum():,}")
    return tuple(datasets)


