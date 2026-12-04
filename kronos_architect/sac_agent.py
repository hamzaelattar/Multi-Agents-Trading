
import numpy as np

from stable_baselines3 import SAC


RISK_STATE_DIM = 9
CAPITAL_INITIAL = 10000.0


# ============================================================
# RISK STATE SPACE
# ============================================================

def build_risk_state(
    observation,
    signal,
    drawdown,
    ood_score,
    capital_initial=CAPITAL_INITIAL
):

    market = observation["market"]
    portfolio = observation["portfolio"]

    # Informations du portefeuille
    cash = portfolio[0]
    gold_value = portfolio[1]
    equity = portfolio[2]

    # Historique des prix Close
    close_prices = market[:, 3]

    # Log Returns
    returns = np.diff(
        np.log(np.maximum(close_prices, 1e-8))
    )

    # Volatilite historique
    volatility = np.std(returns)

    # Exposition actuelle
    exposure = gold_value / max(equity, 1e-8)

    # Construction du Risk State Space
    risk_state = np.array([

        signal["direction"],
        signal["expected_return"],
        signal["cvar"],

        cash / capital_initial,
        equity / capital_initial,

        drawdown,
        volatility,
        exposure,
        ood_score

    ], dtype=np.float32)

    return risk_state


# ============================================================
# SAC AGENT
# ============================================================

def create_sac(env, device="auto"):

    model = SAC(

        policy="MlpPolicy",
        env=env,

        policy_kwargs={
            "net_arch": [256, 128]
        },

        learning_rate=3e-4,

        buffer_size=100_000,
        batch_size=64,
        learning_starts=1_000,

        gamma=0.99,
        tau=0.005,

        train_freq=1,
        gradient_steps=1,

        ent_coef="auto",

        device=device,
        verbose=1
    )

    return model


# ============================================================
# POSITION SIZING
# ============================================================

def get_fraction(
    model,
    risk_state,
    deterministic=True
):

    action, _ = model.predict(
        risk_state,
        deterministic=deterministic
    )

    fraction = float(action.item())

    return fraction


# ============================================================
# ACTION FUSION
# ============================================================

def fuse_actions(direction, fraction):

    action = direction * fraction

    return np.array(
        [action],
        dtype=np.float32
    )
