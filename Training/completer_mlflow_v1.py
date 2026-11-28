
import csv
import hashlib
from pathlib import Path

import mlflow

from .suivi_mlflow import configurer_mlflow


RACINE = Path(__file__).resolve().parent.parent

FICHIER_CSV = RACINE / "Training" / "backtest_V1_mlflow.csv"
FICHIER_MODELE = RACINE / "Training" / "alstmppo.pt"

DATASET = RACINE / "Data_binance" / "DataBinance2025_2026.csv"
DATASET_DVC = Path(str(DATASET) + ".dvc")


def calculer_sha256(chemin):
    """Identifier précisément le contenu d'un fichier."""

    sha256 = hashlib.sha256()

    with open(chemin, "rb") as fichier:
        while True:
            bloc = fichier.read(8 * 1024 * 1024)

            if not bloc:
                break

            sha256.update(bloc)

    return sha256.hexdigest()


def main():

    # 1. Vérifier les fichiers
    for chemin in [FICHIER_CSV, FICHIER_MODELE, DATASET]:

        if not chemin.is_file():
            raise FileNotFoundError(
                f"Fichier introuvable : {chemin}"
            )

    # 2. Retrouver le run V1 existant
    configurer_mlflow()

    experience = mlflow.get_experiment_by_name(
        "XAUUSDT_ALSTM_PPO"
    )

    runs = mlflow.search_runs(
        experiment_ids=[experience.experiment_id],
        filter_string="tags.mlflow.runName = 'V1_Backtest'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list"
    )

    if not runs:
        raise ValueError(
            "Aucun run V1_Backtest trouvé dans MLflow."
        )

    run = runs[0]
    capital_initial = float(
        run.data.params["capital_initial"]
    )

    print(f"Run MLflow retrouvé : {run.info.run_id}")

    # 3. Compléter le run existant
    with mlflow.start_run(run_id=run.info.run_id):

        # Valeurs initiales pour les graphiques
        mlflow.log_metrics({
            "equity_test": capital_initial,
            "drawdown_test_pct": 0.0
        }, step=0)

        # 4. Lire le CSV déjà produit par le backtest
        derniere_ligne = None
        nombre_points = 1
        nombre_decisions = 0

        with open(
            FICHIER_CSV,
            "r",
            encoding="utf-8",
            newline=""
        ) as fichier:

            reader = csv.DictReader(fichier)

            for i, ligne in enumerate(reader, start=1):

                derniere_ligne = ligne
                nombre_decisions = i

                # Un point toutes les 500 décisions
                if i % 500 == 0:

                    mlflow.log_metrics({
                        "equity_test": float(ligne["equity"]),
                        "drawdown_test_pct": float(
                            ligne["drawdown_pct"]
                        )
                    }, step=i)

                    nombre_points += 1

        # 5. Enregistrer aussi la dernière décision
        if derniere_ligne is None:
            raise ValueError("Le CSV du backtest est vide.")

        if nombre_decisions % 500 != 0:

            mlflow.log_metrics({
                "equity_test": float(
                    derniere_ligne["equity"]
                ),
                "drawdown_test_pct": float(
                    derniere_ligne["drawdown_pct"]
                )
            }, step=nombre_decisions)

            nombre_points += 1

        # 6. Sauvegarder les poids dans MLflow
        mlflow.log_artifact(
            str(FICHIER_MODELE),
            artifact_path="modele"
        )

        # 7. Identifier précisément le modèle et la data
        mlflow.log_param(
            "modele_sha256",
            calculer_sha256(FICHIER_MODELE)
        )

        mlflow.log_param(
            "dataset_sha256",
            calculer_sha256(DATASET)
        )

        mlflow.log_param(
            "dataset_fichier",
            DATASET.name
        )

        mlflow.set_tag("version_modele", "V1")

        # 8. Conserver le pointeur DVC, si disponible
        if DATASET_DVC.is_file():

            mlflow.log_artifact(
                str(DATASET_DVC),
                artifact_path="dataset_dvc"
            )

        print("Equity enregistrée.")
        print("Drawdown enregistré.")
        print("Modèle enregistré.")
        print("Empreinte SHA256 du dataset enregistrée.")
        print(f"Points par courbe : {nombre_points}")
        print(f"Décisions traitées : {nombre_decisions}")

    print("MLflow V1 complété avec succès.")


if __name__ == "__main__":
    main()
