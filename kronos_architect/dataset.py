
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

WINDOW = 256

FEATURE_COLUMNS = [
    "open", "high", "low", "close", "volume"
]

N_FEATURES = len(FEATURE_COLUMNS)



class DatasetKronos(Dataset):

    def __init__(self, features, timestamps,
                 open_prices, close_prices, debut, fin):

        self.features = features
        self.timestamps = timestamps
        self.open_prices = open_prices
        self.close_prices = close_prices

        self.debut = debut
        self.fin = fin

        self.premier_t = debut + WINDOW - 1

        self.indices = np.arange(self.premier_t, fin)

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, index):

        t = int(self.indices[index])

        start = t - WINDOW + 1

        return {
            "market": torch.tensor(
                self.features[start:t + 1],
                dtype=torch.float32
            ),

            "timestamps": self.timestamps.iloc[start:t + 1],

            "t": t
        }



def charger_datasets():

    df = pd.read_csv(
        DATA_PATH,
        usecols=["timestamp", "symbol", *FEATURE_COLUMNS]
    )

    # Conversion des timestamps
    dates = pd.to_datetime(
        df["timestamp"], utc=True, errors="raise"
    )

    if not dates.diff().iloc[1:].eq(
        pd.Timedelta(minutes=1)
    ).all():
        raise ValueError("Continuité M1 non respectée.")

    # Données OHLCV
    features = df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    if (features[:, 4] < 0).any():
        raise ValueError("Volumes invalides.")

    open_prices = df["open"].to_numpy(dtype=np.float64)
    close_prices = df["close"].to_numpy(dtype=np.float64)

    # Timestamps Unix en millisecondes
    timestamps = dates

    # Découpage chronologique
    n = len(df)

    fin_train = int(n * 0.70)
    fin_validation = int(n * 0.80)

    args = (
        features,
        timestamps,
        open_prices,
        close_prices
    )

    train = DatasetKronos(*args, 0, fin_train)

    validation = DatasetKronos(
        *args, fin_train, fin_validation
    )

    test = DatasetKronos(*args, fin_validation, n)

    if min(len(train), len(validation), len(test)) < 2:
        raise ValueError("Données insuffisantes.")

    return train, validation, test



if __name__ == "__main__":

    train, validation, test = charger_datasets()

    print("Train :", len(train))
    print("Validation :", len(validation))
    print("Test :", len(test))

    sample = train[0]

    print("\nMarket :", sample["market"].shape)
    print("Timestamps :", sample["timestamps"].shape)
    print("Indice t :", sample["t"])

    loader = DataLoader(
        train, batch_size=32, shuffle=False
    )

    batch = next(iter(loader))

    print("\nBatch Market :", batch["market"].shape)
    print("Batch Timestamps :", batch["timestamps"].shape)
    print("Batch t :", batch["t"].shape)
