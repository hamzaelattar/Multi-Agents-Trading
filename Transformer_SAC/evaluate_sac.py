import argparse
import csv
import json
import math
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import mlflow

from .dataset_transformers import charger_datasets, DATA_PATH
from .train_sac import SACWithMLflow, creer_env, CHECKPOINT_ROOT


RESULTS_ROOT = Path(__file__).resolve().parent.parent / "results_sac"


def charger_env_test():
    train, validation, test = charger_datasets()
    env_test = creer_env(test, entrainement=False)
    del train, validation, test
    if env_test.fin - env_test.debut - 1 <= 0:
        raise ValueError("La période de test est vide.")
    return env_test


def charger_modele(chemin, env_test, device="auto"):
    chemin = Path(chemin).resolve()
    if not chemin.is_file():
        raise FileNotFoundError(chemin)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SACWithMLflow.load(
        str(chemin), env=env_test, device=device, buffer_size=1
    )
    model.policy.set_training_mode(False)
    print("Modèle :", chemin)
    print("Device :", model.device)
    return model


class ComptabiliteFIFO:
    def __init__(self):
        self.lots = deque()
        self.n_achats = 0
        self.n_ventes = 0
        self.n_gagnantes = 0
        self.n_perdantes = 0
        self.n_neutres = 0
        self.gains = 0.0
        self.pertes = 0.0
        self.frais = 0.0
        self.slippage = 0.0

    @property
    def cout_restant(self):
        return math.fsum(qte * cout for qte, cout in self.lots)

    @property
    def quantite_restante(self):
        return math.fsum(qte for qte, _ in self.lots)

    def enregistrer(self, transaction):
        type_tx = transaction["type"]
        qte = float(transaction["quantity"])
        montant = float(transaction["gold_value"])
        frais = float(transaction["fees"])
        prix = float(transaction["price"])
        ouverture = float(transaction["open_price"])
        if not all(math.isfinite(x) for x in (qte, montant, frais, prix, ouverture)):
            raise ValueError("Transaction non finie.")
        if qte < 0 or montant < 0 or frais < 0 or prix <= 0 or ouverture <= 0:
            raise ValueError("Transaction invalide.")
        self.frais += frais
        self.slippage += abs(prix - ouverture) * qte

        if type_tx == "BUY":
            self.n_achats += 1
            if qte > 0:
                self.lots.append((qte, (montant + frais) / qte))
            return None, None

        if type_tx != "SELL":
            raise ValueError(f"Transaction inconnue : {type_tx}")

        self.n_ventes += 1
        restant = qte
        couts = []
        while restant > 0 and self.lots:
            qte_lot, cout_unitaire = self.lots[0]
            prise = min(restant, qte_lot)
            couts.append(prise * cout_unitaire)
            restant -= prise
            if prise == qte_lot:
                self.lots.popleft()
            else:
                self.lots[0] = (qte_lot - prise, cout_unitaire)

        if restant > max(1e-12, qte * 1e-7):
            raise ValueError("La vente dépasse les quantités FIFO disponibles.")

        cout = math.fsum(couts)
        pnl = montant - frais - cout
        if pnl > 1e-9:
            self.n_gagnantes += 1
            self.gains += pnl
        elif pnl < -1e-9:
            self.n_perdantes += 1
            self.pertes -= pnl
        else:
            self.n_neutres += 1
            self.gains += max(pnl, 0.0)
            self.pertes += max(-pnl, 0.0)
        return cout, pnl


def calculer_buy_and_hold(env):
    prix_achat = float(env.open_prices[env.debut + 1]) * (1 + env.slippage)
    montant = env.capital_initial / (1 + env.frais)
    quantite = montant / prix_achat
    return quantite


def calculer_metriques(equity, periods_per_year=None):
    equity = np.asarray(equity, dtype=np.float64)
    if len(equity) < 2 or not np.isfinite(equity).all() or equity[0] <= 0:
        raise ValueError("Courbe d'equity invalide.")
    if np.any(equity[:-1] <= 0):
        raise ValueError("Equity nulle avant la fin de l'épisode.")
    rendements = equity[1:] / equity[:-1] - 1.0
    sommets = np.maximum.accumulate(equity)
    drawdown = 1.0 - equity / sommets
    moyenne = float(np.mean(rendements))
    volatilite = float(np.std(rendements, ddof=1)) if len(rendements) > 1 else None
    downside = float(np.sqrt(np.mean(np.minimum(rendements, 0.0) ** 2)))
    sharpe = moyenne / volatilite if volatilite is not None and volatilite > 0 else None
    sortino = moyenne / downside if downside > 0 else None
    metriques = {
        "initial_equity": float(equity[0]),
        "final_equity": float(equity[-1]),
        "total_return": float(equity[-1] / equity[0] - 1.0),
        "max_drawdown": float(np.max(drawdown)),
        "mean_step_return": moyenne,
        "step_volatility": volatilite,
        "sharpe_per_step": sharpe,
        "sortino_per_step": sortino,
        "n_steps": len(rendements),
    }
    if periods_per_year is not None:
        facteur = math.sqrt(periods_per_year)
        metriques["sharpe_annualized"] = sharpe * facteur if sharpe is not None else None
        metriques["sortino_annualized"] = sortino * facteur if sortino is not None else None
        metriques["annualized_volatility"] = volatilite * facteur if volatilite is not None else None
    return metriques


@torch.inference_mode()
def backtesting(model, env, dossier, log_freq=10_000, periods_per_year=None):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    observation, _ = env.reset(seed=42)
    total = env.fin - env.debut - 1
    if total <= 0:
        raise ValueError("Aucune décision de test disponible.")
    equity = np.empty(total + 1, dtype=np.float64)
    benchmark = np.empty(total + 1, dtype=np.float64)
    equity[0] = benchmark[0] = env.capital_initial
    quantite_bh = calculer_buy_and_hold(env)
    fifo = ComptabiliteFIFO()
    total_reward = 0.0
    decisions = 0
    done = False
    terminated = truncated = False
    n_blocked = 0
    n_hold = 0
    n_buy_requested = 0
    n_sell_requested = 0
    sommet = float(env.capital_initial)

    with (dossier / "equity.csv").open("w", newline="", encoding="utf-8") as fichier_eq, \
         (dossier / "transactions.csv").open("w", newline="", encoding="utf-8") as fichier_tx:
        writer_eq = csv.writer(fichier_eq)
        writer_tx = csv.writer(fichier_tx)
        writer_eq.writerow(["t", "action", "close_price", "cash", "gold_value", "equity", "buy_and_hold_equity", "reward", "drawdown", "n_positions", "n_transactions"])
        writer_tx.writerow(["t", "type", "quantity", "price", "open_price", "gold_value", "fees", "fifo_cost", "realized_pnl"])
        writer_eq.writerow([env.t, "", env.portfolio["gold_price"], env.capital_initial, 0.0, env.capital_initial, env.capital_initial, "", 0.0, 0, 0])
        while not done:
            action, _ = model.predict(observation, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
            if action.shape != (1,) or not np.isfinite(action).all():
                raise ValueError(f"Action invalide à t={env.t}.")
            observation, reward, terminated, truncated, info = env.step(action)
            decisions += 1
            done = bool(terminated or truncated)
            if int(info["t"]) != env.debut + decisions or decisions > total:
                raise RuntimeError("Avancement temporel incohérent.")
            a = float(info["action"])
            n_buy_requested += int(a > 0)
            n_sell_requested += int(a < 0)
            n_hold += int(a == 0)
            transactions = env.portfolio["transactions"]
            if a != 0 and not transactions:
                n_blocked += 1
            for tx in transactions:
                cout, pnl = fifo.enregistrer(tx)
                writer_tx.writerow([tx["t"], tx["type"], tx["quantity"], tx["price"], tx["open_price"], tx["gold_value"], tx["fees"], cout, pnl])
            transactions.clear()
            equity[decisions] = float(info["equity"])
            benchmark[decisions] = quantite_bh * float(info["gold_price"])
            reward = float(reward)
            if not all(math.isfinite(x) for x in (equity[decisions], benchmark[decisions], reward, float(info["cash"]), float(info["gold_value"]))):
                raise ValueError(f"Valeur financière non finie à t={info['t']}.")
            total_reward += reward
            sommet = max(sommet, equity[decisions])
            drawdown = 1.0 - equity[decisions] / sommet
            writer_eq.writerow([info["t"], a, info["gold_price"], info["cash"], info["gold_value"], equity[decisions], benchmark[decisions], reward, drawdown, info["n_positions"], fifo.n_achats + fifo.n_ventes])
            if decisions % log_freq == 0 or done:
                print(f"Test : {decisions:,}/{total:,} | Equity : {equity[decisions]:,.2f} $", flush=True)
            if not done and decisions == total:
                raise RuntimeError("La fin attendue du test n'a pas été signalée.")

    equity = equity[:decisions + 1]
    benchmark = benchmark[:decisions + 1]
    pnl_realise = fifo.gains - fifo.pertes
    pnl_latent = float(env.portfolio["gold_value"]) - fifo.cout_restant
    ecart = float(equity[-1] - equity[0] - pnl_realise - pnl_latent)
    if not math.isclose(ecart, 0.0, abs_tol=max(1e-4, abs(float(equity[-1])) * 1e-7)):
        raise ValueError(f"Comptabilité FIFO incohérente : écart de {ecart:.8f} $.")
    metriques = calculer_metriques(equity, periods_per_year)
    metriques.update({
        "total_reward": total_reward,
        "n_transactions": fifo.n_achats + fifo.n_ventes,
        "n_buy": fifo.n_achats,
        "n_sell": fifo.n_ventes,
        "n_winning_sell_orders": fifo.n_gagnantes,
        "n_losing_sell_orders": fifo.n_perdantes,
        "n_flat_sell_orders": fifo.n_neutres,
        "win_rate": fifo.n_gagnantes / fifo.n_ventes if fifo.n_ventes else None,
        "profit_factor": fifo.gains / fifo.pertes if fifo.pertes > 0 else None,
        "profit_factor_status": "defined" if fifo.pertes > 0 else ("no_losses" if fifo.gains > 0 else "no_realized_profit_or_loss"),
        "gross_realized_gains": fifo.gains,
        "gross_realized_losses": fifo.pertes,
        "realized_pnl": pnl_realise,
        "unrealized_pnl": pnl_latent,
        "fifo_reconciliation_error": ecart,
        "total_fees": fifo.frais,
        "estimated_slippage_cost": fifo.slippage,
        "n_requested_buy": n_buy_requested,
        "n_requested_sell": n_sell_requested,
        "n_exact_hold": n_hold,
        "n_blocked_actions": n_blocked,
        "final_cash": float(env.portfolio["cash"]),
        "final_gold_value": float(env.portfolio["gold_value"]),
        "final_open_positions": len(env.portfolio["positions"]),
        "test_complete": decisions == total,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "test_first_observation_index": int(env.debut),
        "test_last_observation_index": int(env.t),
    })
    metriques_bh = calculer_metriques(benchmark, periods_per_year)
    metriques["excess_return_vs_buy_and_hold"] = metriques["total_return"] - metriques_bh["total_return"]
    return metriques, metriques_bh, equity, benchmark


def generer_graphiques(equity, benchmark, dossier, debut):
    dossier = Path(dossier)
    indices = np.unique(np.linspace(0, len(equity) - 1, min(len(equity), 20_000), dtype=np.int64))
    x = debut + indices
    for nom, valeurs, titre, ylabel in (
        ("equity.png", (equity, benchmark), "Évolution du portefeuille", "Equity ($)"),
        ("drawdown.png", (100 * (equity / np.maximum.accumulate(equity) - 1), 100 * (benchmark / np.maximum.accumulate(benchmark) - 1)), "Drawdown", "Drawdown (%)"),
    ):
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(x, valeurs[0][indices], label="SAC", linewidth=1.1)
        ax.plot(x, valeurs[1][indices], label="Buy & Hold", linewidth=1.0, alpha=0.85)
        ax.set_title(titre)
        ax.set_xlabel("Indice de bougie (dataset nettoyé)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(dossier / nom, dpi=150)
        plt.close(fig)


def enregistrer_resultats(metriques, metriques_bh, dossier, configuration, utiliser_mlflow=True, log_csv=False):
    dossier = Path(dossier)
    rapport = {"configuration": configuration, "sac": metriques, "buy_and_hold": metriques_bh}
    (dossier / "metrics.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    if utiliser_mlflow:
        try:
            mlflow.set_experiment("Transformer_SAC_Backtest")
            with mlflow.start_run(run_name=dossier.name):
                mlflow.log_params({k: v for k, v in configuration.items() if v is not None})
                for prefix, donnees in (("sac", metriques), ("buy_and_hold", metriques_bh)):
                    valeurs = {f"{prefix}_{k}": float(v) for k, v in donnees.items() if isinstance(v, (int, float)) and math.isfinite(v)}
                    mlflow.log_metrics(valeurs)
                for nom in ("metrics.json", "equity.png", "drawdown.png"):
                    mlflow.log_artifact(str(dossier / nom))
                if log_csv:
                    for nom in ("equity.csv", "transactions.csv"):
                        mlflow.log_artifact(str(dossier / nom))
        except Exception as erreur:
            print("MLflow indisponible ; résultats locaux conservés :", erreur)
    return rapport


def main():
    parser = argparse.ArgumentParser(description="Backtesting chronologique du modèle Transformer-SAC.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id", help="Identifiant du run d'entraînement MLflow.")
    source.add_argument("--model", type=Path, help="Chemin explicite vers un modèle ZIP de confiance.")
    parser.add_argument("--final", action="store_true", help="Charger final_sac.zip au lieu de best_sac.zip.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--periods-per-year", type=float, help="Nombre de bougies de décision par an pour annualiser les ratios.")
    parser.add_argument("--log-freq", type=int, default=10_000)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--log-csv", action="store_true")
    args = parser.parse_args()
    if args.final and not args.run_id:
        parser.error("--final nécessite --run-id.")
    if args.log_freq <= 0:
        parser.error("--log-freq doit être strictement positif.")
    if args.periods_per_year is not None and (not math.isfinite(args.periods_per_year) or args.periods_per_year <= 0):
        parser.error("--periods-per-year doit être strictement positif et fini.")
    if args.run_id:
        if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
            parser.error("Identifiant de run invalide.")
        chemin = CHECKPOINT_ROOT / args.run_id / ("final_sac.zip" if args.final else "best_sac.zip")
    else:
        chemin = args.model
    chemin = chemin.resolve()
    if not chemin.is_file():
        raise FileNotFoundError(chemin)
    env_test = charger_env_test()
    model = charger_modele(chemin, env_test, args.device)
    date = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    dossier = RESULTS_ROOT / f"{chemin.stem}_{date}"
    dossier.mkdir(parents=True, exist_ok=False)
    configuration = {
        "source_run_id": args.run_id,
        "model_path": str(chemin),
        "model_timesteps": int(model.num_timesteps),
        "data_path": str(Path(DATA_PATH).resolve()),
        "data_size_bytes": Path(DATA_PATH).stat().st_size,
        "data_mtime_ns": Path(DATA_PATH).stat().st_mtime_ns,
        "test_debut": int(env_test.debut),
        "test_fin_exclusive": int(env_test.fin),
        "capital_initial": env_test.capital_initial,
        "fees_rate": env_test.frais,
        "slippage_rate": env_test.slippage,
        "max_positions": env_test.max_positions,
        "periods_per_year": args.periods_per_year,
        "risk_free_rate_per_step": 0.0,
        "deterministic": True,
        "forced_liquidation": False,
        "win_rate_unit": "sell_order",
        "device": str(model.device),
    }
    print("Dossier des résultats :", dossier)
    metriques, metriques_bh, equity, benchmark = backtesting(model, env_test, dossier, args.log_freq, args.periods_per_year)
    generer_graphiques(equity, benchmark, dossier, env_test.debut)
    enregistrer_resultats(metriques, metriques_bh, dossier, configuration, not args.no_mlflow, args.log_csv)
    print("\n=== RÉSULTATS DU BACKTEST ===")
    for nom, valeur in metriques.items():
        if nom in ("total_return", "max_drawdown", "win_rate", "excess_return_vs_buy_and_hold"):
            affichage = f"{valeur * 100:.4f} %" if valeur is not None else "N/A"
        elif isinstance(valeur, float):
            affichage = f"{valeur:.6g}"
        else:
            affichage = "N/A" if valeur is None else valeur
        print(f"{nom} : {affichage}")
    print(f"Buy & Hold : {metriques_bh['total_return'] * 100:.4f} %")
    print("Résultats sauvegardés dans :", dossier)
    env_test.close()


if __name__ == "__main__":
    main()
