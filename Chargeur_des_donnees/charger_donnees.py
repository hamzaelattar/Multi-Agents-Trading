from pathlib import Path

import numpy as np
import pandas as pd


FICHIER_DONNEES = (
    Path(__file__).resolve().parents[1]
    / "Data_binance"
    / "DataBinance2025_2026.csv"
)

COLONNES_FEATURES = [
    "open", "high", "low", "close", "volume",
    "sma_5", "sma_10", "sma_20", "sma_50",
    "ema_5", "ema_10", "ema_20", "ema_50",
    "rsi_7", "rsi_14",
    "macd_5_13_4", "macd_signal_5_13_4", "macd_hist_5_13_4",
    "macd_5_26_4", "macd_signal_5_26_4", "macd_hist_5_26_4",
    "stoch_k_9_3", "stoch_d_9_3", "stoch_k_14_3", "stoch_d_14_3",
    "cci_14", "atr_7", "atr_14",
    "bb_upper_20_2", "bb_middle_20_2", "bb_lower_20_2",
    "obv_diff_10", "obv_diff_20"
]


def charger_donnees(chemin_csv=FICHIER_DONNEES):

    # 1. Lire le CSV et vérifier les colonnes nécessaires
    donnees = pd.read_csv(
        chemin_csv,
        usecols=["timestamp", *COLONNES_FEATURES],
        dtype={"timestamp": "string"},
        float_precision="round_trip"
    )

    # 2. Trier les bougies par date
    donnees["timestamp"] = pd.to_datetime(
        donnees["timestamp"], format="ISO8601", utc=True
    )
    donnees = donnees.sort_values("timestamp", ignore_index=True)

    # 3. Écarter les 49 premières bougies avant la première SMA 50
    donnees = donnees.iloc[49:]


    # 4. Préparer les 33 variables et conserver les prix bruts pour les transactions
    features = donnees[COLONNES_FEATURES].to_numpy(dtype=np.float32)
    opens = donnees["open"].to_numpy(dtype=np.float64)
    closes = donnees["close"].to_numpy(dtype=np.float64)

    return features, opens, closes
