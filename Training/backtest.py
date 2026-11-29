
import argparse
import csv
import hashlib
import math
from pathlib import Path

import mlflow
import torch

from Chargeur_des_donnees.charger_donnees import (
    FICHIER_DONNEES,
    charger_donnees
)

from . import ALSTM_PPO, TradingEnv

from .suivi_mlflow import (
    EXPERIENCE,
    configurer_mlflow,
    enregistrer_version_dvc
)


def calculer_sha256(chemin):
    """Identifier précisément le contenu d'un fichier."""

    sha256 = hashlib.sha256()

    with open(chemin, "rb") as fichier:
        for bloc in iter(lambda: fichier.read(8 * 1024 * 1024), b""):
            sha256.update(bloc)

    return sha256.hexdigest()


def metriques_backtest(equity, drawdown):
    return {
        "equity_test": float(equity),
        "drawdown_test_pct": float(drawdown)
    }


def backtest(model, env, debut_test, sortie, intervalle_mlflow=500):

    device = next(model.parameters()).device

    # 1. Désactiver l'entraînement
    model.eval()

    # 2. Initialiser le portefeuille
    window, portfolio, positions = env.reset()

    capital_initial = env.portfolio["equity"]

    equity_max = capital_initial
    max_drawdown = 0.0

    done = False
    decisions = 0
    achats = 0
    ventes = 0

    sortie.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 3. Enregistrer les valeurs initiales dans MLflow
    mlflow.log_metrics(
        metriques_backtest(capital_initial, 0.0), step=0
    )

    # 4. Créer le CSV des résultats
    with open(
        sortie,
        "w",
        newline="",
        encoding="utf-8"
    ) as fichier:

        writer = csv.writer(fichier)

        writer.writerow([
            "index_bougie",
            "action",
            "transaction",
            "prix_close",
            "cash",
            "gold_value",
            "equity",
            "reward",
            "drawdown_pct"
        ])

        # 5. Backtest sans modifier les poids
        with torch.inference_mode():

            while not done:

                window_device = window.to(device)

                portfolio_device = portfolio.to(device)

                positions_device = [
                    p.to(device)
                    for p in positions
                ]

                # 6. Décision déterministe PPO
                mean, std, value = model(
                    window_device,
                    portfolio_device,
                    positions_device
                )

                action = torch.tanh(mean).item()

                if not math.isfinite(action):
                    raise ValueError(
                        "Action PPO invalide : NaN ou infini."
                    )

                # 7. Nombre de transactions avant l'action
                transactions_avant = len(
                    env.portfolio["transactions"]
                )

                # 8. Exécuter l'action
                window, portfolio, positions, reward, done = env.step(
                    action
                )

                decisions += 1

                # 9. Détecter la transaction exécutée
                transactions = env.portfolio["transactions"]

                type_transaction = "HOLD"

                if len(transactions) > transactions_avant:

                    type_transaction = transactions[-1]["type"]

                    if type_transaction == "BUY":
                        achats += 1

                    elif type_transaction == "SELL":
                        ventes += 1

                # 10. Récupérer le portefeuille actuel
                p = env.portfolio

                equity = float(p["equity"])

                if not math.isfinite(equity):
                    raise ValueError(
                        "Equity invalide : NaN ou infini."
                    )

                # 11. Calculer le drawdown
                equity_max = max(
                    equity_max,
                    equity
                )

                drawdown = (
                    (equity_max - equity) / equity_max
                ) * 100

                max_drawdown = max(
                    max_drawdown,
                    drawdown
                )

                # 12. Enregistrer chaque décision dans le CSV
                index_bougie = debut_test - 50 + env.t

                writer.writerow([
                    index_bougie,
                    action,
                    type_transaction,
                    float(env.closes[env.t]),
                    p["cash"],
                    p["gold_value"],
                    equity,
                    reward,
                    drawdown
                ])

                # 13. Enregistrer les courbes dans MLflow
                # Un point toutes les 500 décisions
                if decisions % intervalle_mlflow == 0:

                    mlflow.log_metrics(
                        metriques_backtest(equity, drawdown), step=decisions
                    )

                # 14. Afficher la progression
                if decisions % 10000 == 0:

                    print(
                        f"{decisions} décisions | "
                        f"Equity : {equity:.2f} $ | "
                        f"Transactions : {achats + ventes}"
                    )

    # 15. Enregistrer la dernière décision dans MLflow
    if decisions % intervalle_mlflow != 0:

        mlflow.log_metrics(
            metriques_backtest(env.portfolio["equity"], drawdown), step=decisions
        )

    # 16. Calculer les résultats finaux
    capital_final = float(
        env.portfolio["equity"]
    )

    rendement = (
        (capital_final / capital_initial) - 1
    ) * 100

    frais = sum(
        t["fees"]
        for t in env.portfolio["transactions"]
    )

    # 17. Enregistrer les métriques finales dans MLflow
    mlflow.log_metrics({

        "capital_final": capital_final,

        "rendement_pct": float(rendement),

        "max_drawdown_pct": float(max_drawdown),

        "nombre_achats": achats,

        "nombre_ventes": ventes,

        "transactions_totales": achats + ventes,

        "frais_totaux": float(frais),

        "decisions_totales": decisions,

        "positions_ouvertes": len(
            env.portfolio["positions"]
        )
    })

    # 18. Enregistrer le CSV complet dans MLflow
    mlflow.log_artifact(
        str(sortie),
        artifact_path="resultats_backtest"
    )

    # 19. Afficher les résultats
    print("\n========== RESULTATS BACKTEST ==========")

    print(f"Capital initial : {capital_initial:.2f} $")
    print(f"Capital final : {capital_final:.2f} $")
    print(f"Rendement : {rendement:.2f} %")
    print(f"Maximum Drawdown : {max_drawdown:.2f} %")

    print(f"Décisions : {decisions}")
    print(f"Achats : {achats}")
    print(f"Ventes : {ventes}")
    print(f"Transactions totales : {achats + ventes}")

    print(f"Frais totaux : {frais:.2f} $")

    print(
        f"Positions ouvertes : "
        f"{len(env.portfolio['positions'])}"
    )

    print(f"\nRésultats enregistrés : {sortie}")
    print("Métriques et courbes enregistrées dans MLflow.")

    return env.portfolio


def main():

    parser = argparse.ArgumentParser(
        description="Backtest ALSTM-PPO avec MLflow et DVC."
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=FICHIER_DONNEES
    )

    parser.add_argument(
        "--poids",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--sortie",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--nom-run",
        type=str,
        default="ALSTM_PPO_backtest"
    )

    parser.add_argument(
        "--intervalle-mlflow",
        type=int,
        default=500
    )

    args = parser.parse_args()

    if args.intervalle_mlflow < 1:
        parser.error(
            "--intervalle-mlflow doit être positif."
        )

    if not args.csv.is_file():
        raise FileNotFoundError(
            f"Dataset introuvable : {args.csv}"
        )

    if not args.poids.is_file():
        raise FileNotFoundError(
            f"Modèle introuvable : {args.poids}"
        )

    # 1. Charger les données
    features, opens, closes = charger_donnees(args.csv)

    debut_test = len(features) * 80 // 100

    if debut_test < 50:
        raise ValueError(
            "Pas assez de bougies pour l'ALSTM."
        )

    # 2. Choisir le device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 3. Charger les poids entraînés
    sauvegarde = torch.load(
        args.poids,
        map_location=device,
        weights_only=True
    )

    if sauvegarde["debut_test"] != debut_test:

        raise ValueError(
            "Le découpage du dataset est différent "
            "de celui utilisé pendant l'entraînement."
        )

    model = ALSTM_PPO().to(device)

    model.load_state_dict(
        sauvegarde["model_state_dict"]
    )

    model.eval()
    version_modele = sauvegarde.get("portfolio_state", "V1")

    # 4. Créer l'environnement de test
    # Les 50 bougies précédentes servent de contexte
    env = TradingEnv(
        features[debut_test - 50:],
        opens[debut_test - 50:],
        closes[debut_test - 50:]
    )

    print(f"Appareil utilisé : {device}")

    print(
        f"Bougies de test : "
        f"{len(features) - debut_test}"
    )

    # 5. Configurer MLflow
    configurer_mlflow()

    # 6. Créer un run indépendant dans l'expérience de backtest
    client = mlflow.MlflowClient()
    experience = client.get_experiment_by_name(EXPERIENCE)
    nouveau_run = client.create_run(experience.experiment_id, run_name=args.nom_run)

    with mlflow.start_run(run_id=nouveau_run.info.run_id) as run:

        print(f"MLflow Run ID : {run.info.run_id}")

        mlflow.log_params({

            "architecture": "ALSTM_Attention_DeepSets_PPO",

            "portfolio_state": "gold_value",

            "modele_portfolio_state": version_modele,

            "mode": "backtest",

            "politique": "deterministe_tanh_mean",

            "capital_initial": 10000,

            "fee": env.fee,

            "slippage": env.slippage,

            "dataset_csv": str(args.csv),

            "modele_fichier": args.poids.name,

            "bougies_test": len(features) - debut_test,

            "debut_test": debut_test,

            "fenetre_alstm": 50,

            "intervalle_mlflow": args.intervalle_mlflow,

            "device": str(device)
        })

        # 7. Vérifier le dataset DVC
        # et enregistrer sa version exacte dans MLflow
        version_dvc = enregistrer_version_dvc(
            args.csv, avec_sha256=True
        )

        print(f"Dataset DVC : {version_dvc}")

        # 8. Enregistrer les poids du modèle
        # comme artifact MLflow
        mlflow.log_param("modele_sha256", calculer_sha256(args.poids))
        mlflow.set_tag("version_modele", version_modele)
        mlflow.log_artifact(
            str(args.poids),
            artifact_path="modele"
        )

        # 9. Exécuter le backtest
        backtest(
            model,
            env,
            debut_test,
            args.sortie,
            intervalle_mlflow=args.intervalle_mlflow
        )

    print("\nBacktest et enregistrement MLflow terminés.")


if __name__ == "__main__":
    main()
