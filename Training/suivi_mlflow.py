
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



def enregistrer_version_dvc(chemin_csv, avec_sha256=False):
    import hashlib
    import yaml

    csv = Path(chemin_csv).resolve()
    fichier_dvc = Path(str(csv) + ".dvc")

    if not csv.is_file():
        raise FileNotFoundError(f"Dataset introuvable : {csv}")

    if not fichier_dvc.is_file():
        raise FileNotFoundError(
            f"Fichier DVC introuvable : {fichier_dvc}"
        )

    # Lire les métadonnées DVC
    with open(fichier_dvc, encoding="utf-8") as fichier:
        metadata = yaml.safe_load(fichier)

    sortie = metadata["outs"][0]
    version_dvc = sortie["md5"]

    # Vérifier que le CSV correspond réellement à cette version
    empreinte = hashlib.md5()
    sha256 = hashlib.sha256() if avec_sha256 else None

    with open(csv, "rb") as fichier:
        for bloc in iter(lambda: fichier.read(8 * 1024 * 1024), b""):
            empreinte.update(bloc)
            if sha256 is not None:
                sha256.update(bloc)

    if (
        empreinte.hexdigest() != version_dvc
        or csv.stat().st_size != sortie["size"]
    ):
        raise ValueError(
            "Le dataset ne correspond plus à sa version DVC. "
            "Vérifie les modifications avant de lancer dvc add."
        )

    # Enregistrer la version dans le run MLflow actif
    mlflow.log_param("dataset_dvc_md5", version_dvc)
    mlflow.log_param("dataset_dvc_size", sortie["size"])

    if sha256 is not None:
        mlflow.log_param("dataset_sha256", sha256.hexdigest())
        mlflow.log_param("dataset_fichier", csv.name)

    mlflow.log_artifact(
        str(fichier_dvc),
        artifact_path="dataset_dvc"
    )

    print(f"Version DVC enregistrée dans MLflow : {version_dvc}")
    return version_dvc
