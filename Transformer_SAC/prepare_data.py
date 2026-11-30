
from pathlib import Path
import pandas as pd


# Chemin vers notre dataset
DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "Data_binance"
    / "DataBinance2025_2026.csv"
)


def preparer_rendements():


    # 2. Lire les noms des colonnes
    colonnes = pd.read_csv(DATA_PATH, nrows=0).columns.tolist()

    print("Colonnes du dataset :")
    print(colonnes)

    # 3. Trouver la colonne Close
    close_col = next(
        (c for c in colonnes if c.strip().lower() == "close"),
        None
    )

    # 4. Charger uniquement les prix Close
    df = pd.read_csv(DATA_PATH, usecols=[close_col])

    df[close_col] = pd.to_numeric(
        df[close_col], errors="raise"
    )

    # 5. Calculer les trois rendements futurs
    df["target_short"] = (
        df[close_col].shift(-5) 
    )

    df["target_medium"] = (
        df[close_col].shift(-15) 
    )

    df["target_long"] = (
        df[close_col].shift(-30) 
    )

    # 6. Les 30 dernières lignes n'ont pas de cible Long
    df = df.dropna().reset_index(drop=True)

    # 7. Afficher le résultat
    print("\nNombre de lignes utilisables :", len(df))
    print("\nExemples de rendements futurs :")
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    preparer_rendements()
