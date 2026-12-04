
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from dataset import WINDOW, N_FEATURES, charger_datasets


class TradingEnv(gym.Env):

    def __init__(
        self,
        dataset,
        capital_initial=10000.0,
        max_positions=20,
        frais=0.001,
        slippage=0.0005
    ):

        super().__init__()

        self.dataset = dataset

        self.features = dataset.features
        self.open_prices = dataset.open_prices
        self.close_prices = dataset.close_prices

        self.debut = dataset.premier_t
        self.fin = dataset.fin

        self.capital_initial = float(capital_initial)
        self.max_positions = int(max_positions)

        self.frais = float(frais)
        self.slippage = float(slippage)

        self.done = True


        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )


        self.observation_space = spaces.Dict({

            "market": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(WINDOW, N_FEATURES),
                dtype=np.float32
            ),

            "portfolio": spaces.Box(
                low=0.0,
                high=np.inf,
                shape=(4,),
                dtype=np.float32
            ),

            "positions": spaces.Box(
                low=0.0,
                high=np.inf,
                shape=(self.max_positions, 2),
                dtype=np.float32
            ),

            "position_mask": spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self.max_positions,),
                dtype=np.float32
            )
        })




    def initialiser_portfolio(self):

        self.portfolio = {

            "cash": self.capital_initial,

            "gold_price": float(
                self.close_prices[self.t]
            ),

            "gold_value": 0.0,

            "equity": self.capital_initial,

            "positions": [],

            "transactions": []
        }

        self.peak_equity = self.capital_initial


    # ========================================================
    # 2. OBSERVATION
    # ========================================================

    def observation(self):

        # Les 256 dernières bougies OHLCV
        market = self.features[
            self.t - WINDOW + 1:self.t + 1
        ].copy()

        # Informations globales du portefeuille
        portfolio = np.array([

            self.portfolio["cash"],
            self.portfolio["gold_value"],
            self.portfolio["equity"],
            self.portfolio["gold_price"]

        ], dtype=np.float32)

        # Positions ouvertes
        positions = np.zeros(
            (self.max_positions, 2),
            dtype=np.float32
        )

        mask = np.zeros(
            self.max_positions,
            dtype=np.float32
        )

        for i, position in enumerate(
            self.portfolio["positions"]
        ):

            positions[i] = [
                position["gold_value"],
                position["buy_price"]
            ]

            mask[i] = 1.0

        return {
            "market": market,
            "portfolio": portfolio,
            "positions": positions,
            "position_mask": mask
        }




    def get_timestamps(self):

        return self.dataset.timestamps.iloc[
            self.t - WINDOW + 1:self.t + 1
        ]



    def actualiser_portfolio(self, prix):

        for position in self.portfolio["positions"]:

            position["gold_value"] = (
                position["quantity"] * prix
            )

        self.portfolio["gold_price"] = prix

        self.portfolio["gold_value"] = sum(
            p["gold_value"]
            for p in self.portfolio["positions"]
        )

        self.portfolio["equity"] = (
            self.portfolio["cash"]
            + self.portfolio["gold_value"]
        )




    def acheter(self, fraction, prix):

        if self.portfolio["cash"] <= 0:
            return

        if len(self.portfolio["positions"]) >= self.max_positions:
            return

        budget = self.portfolio["cash"] * fraction

        prix_achat = prix * (1 + self.slippage)

        montant = budget / (1 + self.frais)

        fees = montant * self.frais

        quantity = montant / prix_achat

        self.portfolio["cash"] -= budget

        self.portfolio["positions"].append({

            "quantity": quantity,

            "buy_price": prix_achat,

            "gold_value": quantity * prix
        })

        self.portfolio["transactions"].append({

            "type": "BUY",

            "price": prix_achat,

            "quantity": quantity,

            "fees": fees,

            "t": self.t + 1
        })


    # ========================================================
    # 6. VENTE FIFO
    # ========================================================

    def vendre(self, fraction, prix):

        positions = self.portfolio["positions"]

        if not positions:
            return

        quantity_totale = sum(
            p["quantity"] for p in positions
        )

        quantity_a_vendre = (
            quantity_totale * fraction
        )

        restant = quantity_a_vendre

        quantity_vendue = 0.0

        prix_vente = prix * (1 - self.slippage)

        # Vente des positions les plus anciennes
        while restant > 0 and positions:

            position = positions[0]

            if position["quantity"] <= restant:

                quantity = position["quantity"]

                positions.pop(0)

            else:

                quantity = restant

                position["quantity"] -= quantity

            restant -= quantity

            quantity_vendue += quantity

        montant = quantity_vendue * prix_vente

        fees = montant * self.frais

        self.portfolio["cash"] += montant - fees

        self.portfolio["transactions"].append({

            "type": "SELL",

            "price": prix_vente,

            "quantity": quantity_vendue,

            "fees": fees,

            "t": self.t + 1
        })


    # ========================================================
    # 7. INFORMATIONS SUPPLEMENTAIRES
    # ========================================================

    def get_info(self):

        equity = self.portfolio["equity"]

        drawdown = (
            self.peak_equity - equity
        ) / max(self.peak_equity, 1e-8)

        return {
            "t": self.t,
            "cash": self.portfolio["cash"],
            "gold_value": self.portfolio["gold_value"],
            "gold_price": self.portfolio["gold_price"],
            "equity": equity,
            "drawdown": drawdown,
            "n_positions": len(
                self.portfolio["positions"]
            ),
            "n_transactions": len(
                self.portfolio["transactions"]
            )
        }


    # ========================================================
    # 8. RESET
    # ========================================================

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        self.t = self.debut

        self.initialiser_portfolio()

        self.done = False

        return self.observation(), self.get_info()


    # ========================================================
    # 9. STEP
    # ========================================================

    def step(self, action):

        if self.done:
            raise RuntimeError(
                "Episode terminé. Appeler reset()."
            )

        action = float(
            np.asarray(action).reshape(-1)[0]
        )

        if not np.isfinite(action):
            raise ValueError("Action invalide.")

        action = float(np.clip(action, -1.0, 1.0))

        equity_avant = self.portfolio["equity"]

        # Bougie suivante
        prochain_t = self.t + 1

        open_next = float(
            self.open_prices[prochain_t]
        )

        close_next = float(
            self.close_prices[prochain_t]
        )

        # Actualisation à l'ouverture
        self.actualiser_portfolio(open_next)

        # Exécution de l'action
        if action > 0:

            self.acheter(action, open_next)

        elif action < 0:

            self.vendre(abs(action), open_next)

        # Actualisation à la clôture
        self.actualiser_portfolio(close_next)

        equity_apres = self.portfolio["equity"]

        # Reward : variation relative de l'equity
        reward = (
            equity_apres - equity_avant
        ) / max(equity_avant, 1e-8)

        # Actualisation du maximum historique
        self.peak_equity = max(
            self.peak_equity,
            equity_apres
        )

        # Avancer dans le marché
        self.t = prochain_t

        # Conditions de fin
        terminated = bool(equity_apres <= 0)

        truncated = bool(self.t >= self.fin - 1)

        self.done = terminated or truncated

        info = self.get_info()

        info["action"] = action

        return (
            self.observation(),
            float(reward),
            terminated,
            truncated,
            info
        )


# ============================================================
# 10. TEST
# ============================================================

if __name__ == "__main__":

    from gymnasium.utils.env_checker import check_env

    train, validation, test = charger_datasets()

    env = TradingEnv(train)

    check_env(env, skip_render_check=True)

    observation, info = env.reset()

    print("=== OBSERVATION ===")

    for key, value in observation.items():

        print(key, ":", value.shape)

    print("\nTimestamps :", len(env.get_timestamps()))

    print("Instant t :", env.t)

    # Achat de 25 % du cash disponible
    action = np.array([0.25], dtype=np.float32)

    observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    print("\n=== APRES ACHAT ===")

    print("Reward :", reward)

    print("Portfolio :", env.portfolio)

    print("Info :", info)

    print("\nENVIRONMENT : OK")
