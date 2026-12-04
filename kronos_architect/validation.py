"""Deterministic evaluation on an independent chronological split."""

import csv
from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch

from . import all as core
from .checkpoint_manager import atomic_file
from .wrappers import decide, qrdqn_observation


@dataclass
class FinancialMetrics:
    capital: float
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    reward_sum: float = 0.0
    equity: float = 0.0
    max_drawdown: float = 0.0
    transactions: int = 0
    fees: float = 0.0

    def add(self, reward, info, env):
        self.count += 1
        delta = reward - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (reward - self.mean)
        self.reward_sum += reward
        self.equity = info["equity"]
        self.max_drawdown = max(self.max_drawdown, info["drawdown"])
        self.fees += sum(item["fees"] for item in env.portfolio["transactions"][self.transactions :])
        self.transactions = info["n_transactions"]

    def values(self):
        equity = self.equity if self.count else self.capital
        volatility = sqrt(max(self.m2 / (self.count - 1), 0.0)) if self.count > 1 else 0.0
        return {
            "episode_reward": self.reward_sum,
            "capital_final": equity,
            "equity": equity,
            "cumulative_return": equity / self.capital - 1,
            "maximum_drawdown": self.max_drawdown,
            "sharpe_ratio": self.mean / volatility * sqrt(365 * 24 * 60) if volatility else 0.0,
            "transactions": self.transactions,
            "total_fees": self.fees,
        }


@torch.no_grad()
def evaluate(qr, sac, vae, dataset, cache, env_options, *, max_steps=None, collect_curve=False):
    cache.require_complete()
    env = core.TradingEnv(dataset, **env_options)
    observation, info = env.reset()
    metrics = FinancialMetrics(env.capital_initial)
    curve = []
    modes = {module: module.training for policy in (qr.policy, sac.policy) for module in policy.modules()}
    try:
        while not env.done and (max_steps is None or metrics.count < max_steps):
            enriched = qrdqn_observation(observation, cache, info["t"])
            choice = decide(qr, sac, vae, enriched, info, env.capital_initial, training=False)
            observation, reward, _, _, info = env.step(choice.action())
            metrics.add(reward, info, env)
            if collect_curve:
                curve.append(
                    {
                        "timestamp": dataset.timestamps.iloc[info["t"]].isoformat(),
                        "dataset_index": info["t"],
                        "equity": info["equity"],
                        "drawdown": info["drawdown"],
                        "reward": reward,
                        "direction": choice.direction,
                        "fraction": choice.fraction,
                        "action": info["action"],
                    }
                )
    finally:
        for module, mode in modes.items():
            module.training = mode
    return metrics.values(), curve


def save_curve(path, rows):
    if not rows:
        return
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with atomic_file(path, "w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    figure = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(figure)
    equity, drawdown = figure.subplots(2, 1, sharex=True)
    steps = [row["dataset_index"] for row in rows]
    equity.plot(steps, [row["equity"] for row in rows])
    equity.set_ylabel("Valeur du portefeuille")
    drawdown.plot(steps, [100 * row["drawdown"] for row in rows], color="tab:red")
    drawdown.set_ylabel("Drawdown (%)")
    drawdown.set_xlabel("Indice de la bougie M1")
    with atomic_file(path.with_suffix(".png"), "wb") as file:
        figure.savefig(file, format="png", dpi=140)
