
from pathlib import Path

import mlflow


RACINE_PROJET = Path(__file__).resolve().parent.parent
BASE_MLFLOW = RACINE_PROJET / "mlflow.db"

EXPERIENCE = "XAUUSDT_ALSTM_PPO"


def configurer_mlflow():

    # Base SQLite locale dans la racine du projet
    uri = f"sqlite:///{BASE_MLFLOW.as_posix()}"

    mlflow.set_tracking_uri(uri)

    # Créer l'expérience si elle n'existe pas
    mlflow.set_experiment(EXPERIENCE)
