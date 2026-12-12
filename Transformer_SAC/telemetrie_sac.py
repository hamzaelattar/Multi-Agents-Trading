from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd


def decision(env, info, reward):
    ordre = info["execution"] or {}
    t = info["t"]
    instants = getattr(env, "bar_open_times_ns", None)
    return {
        "bougie_observee": t - 1,
        "bougie_suivante": t,
        "decision_ns": int(instants[t - 1]) if instants is not None else None,
        "ouverture_suivante_ns": int(instants[t]) if instants is not None else None,
        "action": info["action"],
        "statut": info["statut_action"],
        "equity": info["equity"],
        "cash": info["cash"],
        "exposition": info["gold_value"] / max(info["equity"], 1e-8),
        "positions": info["n_positions"],
        "prix_ouverture": info["prix_ouverture"],
        "prix_cloture": info["gold_price"],
        "prix_execution": ordre.get("price"),
        "quantite": ordre.get("quantity", 0.0),
        "volume_usd": ordre.get("gold_value", 0.0),
        "frais_usd": ordre.get("fees", 0.0),
        "slippage_usd": ordre.get("quantity", 0.0) * abs(
            ordre.get("price", info["prix_ouverture"]) - info["prix_ouverture"]
        ),
        "reward": float(reward),
    }


def statistiques(decisions):
    if not decisions:
        return {}
    n = len(decisions)
    statuts = Counter(ligne["statut"] for ligne in decisions)
    quantiles = pd.Series([ligne["action"] for ligne in decisions]).quantile([.05, .5, .95])
    return {
        "decisions": n,
        **{f"actions_{nom}": statuts[nom] for nom in (
            "buy", "sell", "attente", "vente_sans_position", "achat_sans_cash", "limite_positions"
        )},
        "fraction_executee": (statuts["buy"] + statuts["sell"]) / n,
        "fraction_en_cash": sum(ligne["positions"] == 0 for ligne in decisions) / n,
        "fraction_actions_saturees": sum(abs(ligne["action"]) >= 0.99 for ligne in decisions) / n,
        "exposition_moyenne": sum(ligne["exposition"] for ligne in decisions) / n,
        "equity_moyenne": sum(ligne["equity"] for ligne in decisions) / n,
        "cash_moyen": sum(ligne["cash"] for ligne in decisions) / n,
        "positions_moyennes": sum(ligne["positions"] for ligne in decisions) / n,
        "action_moyenne": sum(ligne["action"] for ligne in decisions) / n,
        "reward_moyenne": sum(ligne["reward"] for ligne in decisions) / n,
        "frais_usd": sum(ligne["frais_usd"] for ligne in decisions),
        "slippage_usd": sum(ligne["slippage_usd"] for ligne in decisions),
        "volume_usd": sum(ligne["volume_usd"] for ligne in decisions),
        **{f"action_q{round(quantile * 100):02d}": float(valeur)
           for quantile, valeur in quantiles.items()},
    }


def enregistrer_decisions(decisions, dossier_mlflow, nom):
    if not decisions:
        return
    donnees = pd.DataFrame(decisions)
    for colonne in ("decision_ns", "ouverture_suivante_ns"):
        donnees[colonne.removesuffix("_ns") + "_utc"] = pd.to_datetime(
            donnees.pop(colonne), unit="ns", utc=True
        )
    with TemporaryDirectory() as dossier:
        chemin = Path(dossier) / f"{nom}.csv.gz"
        donnees.to_csv(chemin, index=False)
        mlflow.log_artifact(str(chemin), artifact_path=dossier_mlflow)
