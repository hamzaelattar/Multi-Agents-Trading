

import argparse
import csv
import math
from pathlib import Path
import mlflow
from .suivi_mlflow import configurer_mlflow

import torch

from Chargeur_des_donnees.charger_donnees import (
    FICHIER_DONNEES,
    charger_donnees
)
from . import ALSTM_PPO, TradingEnv


FICHIER_POIDS = Path(__file__).with_name("alstmppo.pt")
FICHIER_RESULTATS = Path(__file__).with_name("backtest_resultats.csv")


def backtest(model, env, debut_test, sortie):

    device = next(model.parameters()).device

    # 1. Désactiver l'entraînement
    model.eval()

    # 2. Nouveau portefeuille de 10 000 $
    window, portfolio, positions = env.reset()

    capital_initial = env.portfolio["equity"]
    equity_max = capital_initial
    max_drawdown = 0.0

    done = False
    decisions = 0
    achats = 0
    ventes = 0

    sortie.parent.mkdir(parents=True, exist_ok=True)

    # 3. Enregistrer l'évolution du portefeuille
    with open(sortie, "w", newline="", encoding="utf-8") as fichier:

        writer = csv.writer(fichier)

        writer.writerow([
            "index_bougie",
            "action",
            "transaction",
            "prix_close",
            "cash",
            "gold_quantity",
            "equity",
            "reward",
            "drawdown_pct"
        ])

        # 4. Parcourir les bougies de test
        with torch.inference_mode():

            while not done:

                # Préparer les observations
                window_device = window.to(device)
                portfolio_device = portfolio.to(device)
                positions_device = [
                    p.to(device) for p in positions
                ]

                # 5. Obtenir la décision du modèle final
                mean, std, value = model(
                    window_device,
                    portfolio_device,
                    positions_device
                )

                # Action déterministe pour le backtest
                action = torch.tanh(mean).item()

                if not math.isfinite(action):
                    raise ValueError(
                        "Action non valide : NaN ou infini."
                    )

                # Nombre de transactions avant l'action
                transactions_avant = len(
                    env.portfolio["transactions"]
                )

                # 6. Exécuter l'action dans TradingEnv
                window, portfolio, positions, reward, done = env.step(
                    action
                )

                decisions += 1

                # 7. Identifier la transaction réalisée
                transactions = env.portfolio["transactions"]

                type_transaction = "HOLD"

                if len(transactions) > transactions_avant:

                    type_transaction = transactions[-1]["type"]

                    if type_transaction == "BUY":
                        achats += 1

                    elif type_transaction == "SELL":
                        ventes += 1

                # 8. Récupérer le portefeuille
                p = env.portfolio

                equity = p["equity"]

                if not math.isfinite(equity):
                    raise ValueError(
                        "Equity non valide : NaN ou infini."
                    )

                # 9. Calculer le drawdown
                equity_max = max(equity_max, equity)

                drawdown = (
                    (equity_max - equity) / equity_max
                ) * 100

                max_drawdown = max(
                    max_drawdown,
                    drawdown
                )

                # 10. Enregistrer cette décision
                index_bougie = debut_test - 50 + env.t

                writer.writerow([
                    index_bougie,
                    action,
                    type_transaction,
                    float(env.closes[env.t]),
                    p["cash"],
                    p["gold_quantity"],
                    equity,
                    reward,
                    drawdown
                ])

                if decisions % 10000 == 0:
                    print(
                        f"{decisions} décisions | "
                        f"Equity : {equity:.2f} $ | "
                        f"Transactions : {achats + ventes}"
                    )

    # 11. Calculer les résultats finaux
    capital_final = env.portfolio["equity"]

    rendement = (
        (capital_final / capital_initial) - 1
    ) * 100

    frais = sum(
        t["fees"]
        for t in env.portfolio["transactions"]
    )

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
    print(f"Positions ouvertes : {len(env.portfolio['positions'])}")

    print(f"\nRésultats enregistrés : {sortie}")


    # 12. Enregistrer les résultats dans MLflow
    configurer_mlflow()

    with mlflow.start_run(run_name="V1_Backtest"):

        mlflow.log_params({
            "architecture": "ALSTM_Attention_DeepSets_PPO",
            "mode": "backtest",
            "capital_initial": capital_initial,
            "politique": "deterministe_tanh_mean"
        })

        mlflow.log_metrics({
            "capital_final": float(capital_final),
            "rendement_pct": float(rendement),
            "max_drawdown_pct": float(max_drawdown),
            "nombre_achats": achats,
            "nombre_ventes": ventes,
            "transactions_totales": achats + ventes,
            "frais_totaux": float(frais)
        })

        # Sauvegarder les résultats détaillés
        mlflow.log_artifact(str(sortie))

        print("Résultats enregistrés dans MLflow.")


    return env.portfolio


def main():

    parser = argparse.ArgumentParser(
        description="Backtest du modèle ALSTM-PPO."
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=FICHIER_DONNEES
    )

    parser.add_argument(
        "--poids",
        type=Path,
        default=FICHIER_POIDS
    )

    parser.add_argument(
        "--sortie",
        type=Path,
        default=FICHIER_RESULTATS
    )

    args = parser.parse_args()

    # 1. Charger les données
    features, opens, closes = charger_donnees(args.csv)

    debut_test = len(features) * 80 // 100

    # 2. Charger le modèle entraîné
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    sauvegarde = torch.load(
        args.poids,
        map_location=device,
        weights_only=True
    )

    # Vérifier que le découpage correspond à l'entraînement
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

    # 3. Construire l'environnement de test
    # Les 50 dernières bougies d'entraînement servent
    # de contexte pour la première décision de test.
    env = TradingEnv(
        features[debut_test - 50:],
        opens[debut_test - 50:],
        closes[debut_test - 50:]
    )

    print(f"Appareil utilisé : {device}")
    print(f"Bougies de test : {len(features) - debut_test}")

    # 4. Lancer le backtest
    backtest(
        model,
        env,
        debut_test,
        args.sortie
    )


if __name__ == "__main__":
    main()
