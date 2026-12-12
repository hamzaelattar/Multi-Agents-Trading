import gymnasium as gym
from gymnasium import spaces
import numpy as np


class TradingEnvSAC(gym.Env):

    def __init__(
        self,
        features,
        open_prices,
        close_prices,
        debut,
        fin,
        capital_initial=10000.0,
        max_positions=20,
        frais=0.001,
        slippage=0.0005
    ):

        super().__init__()

        self.features = np.asarray(features, dtype=np.float32)
        self.open_prices = np.asarray(open_prices, dtype=np.float64)
        self.close_prices = np.asarray(close_prices, dtype=np.float64)

        self.debut = int(debut)
        self.fin = int(fin)
        self.t = self.debut

        self.capital_initial = float(capital_initial)
        self.max_positions = int(max_positions)

        # Espace des actions
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        # Espace des observations
        self.observation_space = spaces.Dict({

            "market": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(50, 33),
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

        # Initialisation du portefeuille
        self.initialiser_portfolio()
        self.frais = float(frais)
        self.slippage = float(slippage)


    def initialiser_portfolio(self):

        self.portfolio = {
            "cash": self.capital_initial,
            "gold_price": float(self.close_prices[self.t]),
            "gold_value": 0.0,
            "equity": self.capital_initial,
            "positions": [],
            "transactions": []
        }


    def observation(self):

        # 1. Les 50 dernières bougies
        market = self.features[
            self.t - 49:self.t + 1
        ].copy()

        # 2. État global du portefeuille
        portfolio = np.array([
            self.portfolio["cash"],
            self.portfolio["gold_value"],
            self.portfolio["equity"],
            self.portfolio["gold_price"]
        ], dtype=np.float32)

        # 3. Initialisation des positions
        positions = np.zeros(
            (self.max_positions, 2),
            dtype=np.float32
        )

        mask = np.zeros(
            self.max_positions,
            dtype=np.float32
        )

        lots = self.portfolio["positions"]

        for i, position in enumerate(lots[:self.max_positions]):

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
    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        self.t = self.debut

        self.initialiser_portfolio()

        self.steps = 0
        self.done = False

        return self.observation(), {}

    def step(self, action):

        # ==================================================
        # 1. VERIFICATION DE L'ACTION
        # ==================================================

        if self.done:
            raise RuntimeError("Épisode terminé. Appeler reset().")

        action = float(np.asarray(action).reshape(-1)[0])


        action = float(np.clip(action, -1.0, 1.0))
        n_transactions_avant = len(self.portfolio["transactions"])

        # Sauvegarder l'equity avant l'action
        equity_avant = self.portfolio["equity"]

        # ==================================================
        # 2. RECUPERATION DES PRIX
        # ==================================================

        close_t = float(self.close_prices[self.t])

        prochain_t = self.t + 1

        open_next = float(self.open_prices[prochain_t])

        close_next = float(self.close_prices[prochain_t])

        if not all(
            np.isfinite(p) and p > 0
            for p in (close_t, open_next, close_next)
        ):
            raise ValueError("Prix du marché invalide.")

        # ==================================================
        # 3. ACTUALISATION A L'OUVERTURE
        # ==================================================

        ratio = open_next / close_t

        for position in self.portfolio["positions"]:
            position["gold_value"] *= ratio

        self.portfolio["gold_value"] = sum(
            position["gold_value"]
            for position in self.portfolio["positions"]
        )

        self.portfolio["gold_price"] = open_next

        self.portfolio["equity"] = (
            self.portfolio["cash"]
            + self.portfolio["gold_value"]
        )

        # ==================================================
        # 4. ACHAT
        # ==================================================

        if (
            action > 0
            and self.portfolio["cash"] > 0
            and len(self.portfolio["positions"]) < self.max_positions
        ):

            # Budget disponible pour l'achat
            budget = self.portfolio["cash"] * action

            # Prix d'achat avec slippage
            prix_achat = open_next * (1 + self.slippage)

            # Montant investi hors frais
            montant = budget / (1 + self.frais)

            # Frais de transaction
            fees = montant * self.frais

            # Valeur de la position au prix du marché
            gold_value = montant * (open_next / prix_achat)

            # Déduire le budget du cash
            self.portfolio["cash"] -= budget

            # Ajouter une position
            self.portfolio["positions"].append({
                "buy_price": prix_achat,
                "gold_value": gold_value
            })

            # Enregistrer la transaction
            self.portfolio["transactions"].append({
                "type": "BUY",
                "gold_value": montant,
                "price": prix_achat,
                "quantity": montant / prix_achat,
                "fees": fees,
                "t": prochain_t,
                "open_price": open_next
            })

        # ==================================================
        # 5. VENTE FIFO
        # ==================================================

        elif action < 0 and self.portfolio["gold_value"] > 0:

            # Montant à vendre au prix du marché
            montant_vente = abs(action) * self.portfolio["gold_value"]

            # Prix de vente avec slippage
            prix_vente = open_next * (1 - self.slippage)

            restant = montant_vente

            # Vente des positions selon FIFO
            while restant > 0 and self.portfolio["positions"]:

                position = self.portfolio["positions"][0]

                if position["gold_value"] <= restant:

                    restant -= position["gold_value"]

                    self.portfolio["positions"].pop(0)

                else:

                    position["gold_value"] -= restant

                    restant = 0.0

            # Montant effectivement vendu
            montant_vendu = montant_vente - restant

            # Montant reçu avant frais
            montant = montant_vendu * (prix_vente / open_next)

            # Frais de transaction
            fees = montant * self.frais

            # Ajouter le montant net au cash
            self.portfolio["cash"] += montant - fees

            # Enregistrer la transaction
            self.portfolio["transactions"].append({
                "type": "SELL",
                "gold_value": montant,
                "price": prix_vente,
                "quantity": montant / prix_vente,
                "fees": fees,
                "t": prochain_t,
                "open_price": open_next
            })

        # ==================================================
        # 6. ACTUALISATION A LA CLOTURE
        # ==================================================

        ratio = close_next / open_next

        for position in self.portfolio["positions"]:
            position["gold_value"] *= ratio

        self.portfolio["gold_value"] = sum(
            position["gold_value"]
            for position in self.portfolio["positions"]
        )

        self.portfolio["gold_price"] = close_next

        self.portfolio["equity"] = (
            self.portfolio["cash"]
            + self.portfolio["gold_value"]
        )

        # ==================================================
        # 7. CALCUL DE LA RECOMPENSE
        # ==================================================

        equity_apres = self.portfolio["equity"]

        reward = (
            equity_apres - equity_avant
        ) / max(equity_avant, 1e-8)

        reward = float(reward)

        # ==================================================
        # 8. AVANCEMENT DU TEMPS
        # ==================================================

        self.t = prochain_t

        self.steps += 1

        # ==================================================
        # 9. CONDITIONS DE FIN
        # ==================================================

        terminated = bool(self.portfolio["equity"] <= 0.0)

        truncated = bool(self.t >= self.fin - 1)

        self.done = terminated or truncated

        # ==================================================
        # 10. INFORMATIONS SUPPLEMENTAIRES
        # ==================================================

        transactions = self.portfolio["transactions"]
        execution = transactions[-1] if len(transactions) > n_transactions_avant else None
        if execution is not None:
            statut_action = execution["type"].lower()
        elif action < 0:
            statut_action = "vente_sans_position"
        elif action > 0:
            statut_action = "achat_sans_cash" if self.portfolio["cash"] <= 0 else "limite_positions"
        else:
            statut_action = "attente"

        info = {
            "t": self.t,
            "action": action,
            "statut_action": statut_action,
            "execution": execution,
            "prix_ouverture": open_next,
            "cash": self.portfolio["cash"],
            "gold_value": self.portfolio["gold_value"],
            "gold_price": self.portfolio["gold_price"],
            "equity": self.portfolio["equity"],
            "n_positions": len(self.portfolio["positions"]),
            "n_transactions": len(self.portfolio["transactions"])
        }

        # ==================================================
        # 11. RETOUR GYMNASIUM
        # ==================================================

        return self.observation(), reward, terminated, truncated, info


if __name__ == "__main__":

    from stable_baselines3.common.env_checker import check_env

    # Données artificielles
    features = np.zeros((100, 33), dtype=np.float32)

    open_prices = np.full(100, 2000.0)
    close_prices = np.full(100, 2000.0)

    # Création de l'environnement
    env = TradingEnvSAC(
        features=features,
        open_prices=open_prices,
        close_prices=close_prices,
        debut=49,
        fin=100,
        capital_initial=10000.0,
        max_positions=20
    )

    # Vérification de l'environnement
    check_env(env, warn=True)

    print("Environnement : OK")
