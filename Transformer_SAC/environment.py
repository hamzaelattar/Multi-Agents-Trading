
import gymnasium as gym
from gymnasium import spaces

import numpy as np
import pandas as pd

from .dataset_transformers import (
    DATA_PATH,
    FEATURE_COLUMNS,
    WINDOW
)


# ============================================================
# 1. CHARGER LES DONNÉES BRUTES
# ============================================================

def charger_marche():

    df = pd.read_csv(DATA_PATH)

    # Supprimer les 49 bougies initiales incomplètes
    df = df.iloc[49:].reset_index(drop=True)

    if df["timestamp"].isna().any():
        raise ValueError("Timestamps manquants")

    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("Timestamps non triés")

    if df["timestamp"].duplicated().any():
        raise ValueError("Timestamps dupliqués")

    # Aucune normalisation
    features = df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    open_prices = df["open"].to_numpy(
        dtype=np.float64
    )

    close_prices = df["close"].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(features).all():
        raise ValueError("Features invalides")

    if not np.isfinite(open_prices).all():
        raise ValueError("Open invalides")

    if not np.isfinite(close_prices).all():
        raise ValueError("Close invalides")

    if (open_prices <= 0).any() or (close_prices <= 0).any():
        raise ValueError("Prix non positifs")

    return features, open_prices, close_prices


# ============================================================
# 2. ENVIRONNEMENT GYMNASIUM
# ============================================================

class TradingEnvSAC(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        features,
        open_prices,
        close_prices,
        debut,
        fin,
        capital_initial=10000.0,
        frais=0.001,
        slippage=0.0005,
        max_positions=20,
        max_episode_steps=512,
        random_start=False
    ):

        super().__init__()

        self.features = features
        self.open_prices = open_prices
        self.close_prices = close_prices

        # Période de l'environnement
        self.debut = int(debut)
        self.fin = int(fin)

        self.capital_initial = float(capital_initial)
        self.frais = float(frais)
        self.slippage = float(slippage)

        self.max_positions = int(max_positions)
        self.max_episode_steps = max_episode_steps
        self.random_start = random_start

        # Vérifications
        if self.features.ndim != 2:
            raise ValueError("Features : matrice attendue")

        if self.features.shape[1] != 33:
            raise ValueError("33 features attendues")

        n = len(self.features)

        if len(open_prices) != n or len(close_prices) != n:
            raise ValueError("Longueurs des données différentes")

        if not (
            WINDOW - 1 <= self.debut < self.fin - 1 <= n - 1
        ):
            raise ValueError("Période invalide")

        if self.capital_initial <= 0:
            raise ValueError("Capital initial invalide")

        if not 0 <= self.frais < 1:
            raise ValueError("Frais invalides")

        if not 0 <= self.slippage < 1:
            raise ValueError("Slippage invalide")

        if self.max_positions < 1:
            raise ValueError("max_positions doit être positif")

        if (
            max_episode_steps is not None
            and max_episode_steps < 1
        ):
            raise ValueError("max_episode_steps invalide")

        # ----------------------------------------------------
        # ESPACE DES ACTIONS SAC
        # ----------------------------------------------------

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        # ----------------------------------------------------
        # ESPACE DES OBSERVATIONS
        # ----------------------------------------------------

        self.observation_space = spaces.Dict({

            # 50 bougies x 33 features
            "market": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(50, 33),
                dtype=np.float32
            ),

            # Cash, exposition, prix, valeur or, equity
            "portfolio": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(5,),
                dtype=np.float32
            ),

            # Positions pour DeepSets
            "positions": spaces.Box(
                low=0.0,
                high=np.inf,
                shape=(self.max_positions, 2),
                dtype=np.float32
            ),

            # 1 = position réelle, 0 = emplacement vide
            "position_mask": spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self.max_positions,),
                dtype=np.float32
            )
        })

        self.t = self.debut
        self.cash = self.capital_initial

        # Chaque lot contient :
        # {"qty": quantité d'or, "entry": prix d'achat}
        self.lots = []

        self.steps = 0
        self.done = False

    # ========================================================
    # 3. CALCUL DU PORTEFEUILLE
    # ========================================================

    def quantite_or(self):

        return sum(
            lot["qty"] for lot in self.lots
        )

    def equity(self, prix):

        return (
            self.cash
            + self.quantite_or() * prix
        )

    # ========================================================
    # 4. CONSTRUIRE L'OBSERVATION
    # ========================================================

    def observation(self):

        prix = float(self.close_prices[self.t])

        quantite = self.quantite_or()
        valeur_or = quantite * prix

        equity = self.cash + valeur_or

        exposition = (
            valeur_or / equity
            if equity > 0 else 0.0
        )

        # Historique des 50 bougies
        market = self.features[
            self.t - WINDOW + 1:self.t + 1
        ].copy()

        # 5 valeurs du portefeuille
        portfolio = np.array(
            [
                self.cash,
                exposition,
                prix,
                valeur_or,
                equity
            ],
            dtype=np.float32
        )

        # Positions pour DeepSets
        positions = np.zeros(
            (self.max_positions, 2),
            dtype=np.float32
        )

        mask = np.zeros(
            self.max_positions,
            dtype=np.float32
        )

        for i, lot in enumerate(self.lots):

            positions[i, 0] = lot["qty"] * prix
            positions[i, 1] = lot["entry"]

            mask[i] = 1.0

        return {
            "market": market,
            "portfolio": portfolio,
            "positions": positions,
            "position_mask": mask
        }

    # ========================================================
    # 5. RESET
    # ========================================================

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        self.t = self.debut

        # Option : commencer à une position aléatoire
        # dans la période d'entraînement.
        if self.random_start:

            if self.max_episode_steps is None:
                derniere_entree = self.fin - 2
            else:
                derniere_entree = max(
                    self.debut,
                    self.fin - self.max_episode_steps - 1
                )

            self.t = int(
                self.np_random.integers(
                    self.debut,
                    derniere_entree + 1
                )
            )

        self.cash = self.capital_initial
        self.lots = []

        self.steps = 0
        self.done = False

        return self.observation(), {}

    # ========================================================
    # 6. ACHETER DE L'OR
    # ========================================================

    def acheter(self, fraction, prix_execution):

        # Budget total, frais inclus
        budget = self.cash * fraction

        if budget <= 0:
            return 0.0

        # Montant réellement investi dans l'or
        montant_or = budget / (1.0 + self.frais)

        frais_payes = montant_or * self.frais

        quantite = montant_or / prix_execution

        self.cash -= montant_or + frais_payes

        self.cash = max(self.cash, 0.0)

        # Nouvelle position
        if len(self.lots) < self.max_positions:

            self.lots.append({
                "qty": quantite,
                "entry": prix_execution
            })

        else:

            # Si le nombre maximal de lots est atteint,
            # regrouper le nouvel achat avec le dernier lot.
            dernier = self.lots[-1]

            ancienne_quantite = dernier["qty"]
            nouvelle_quantite = ancienne_quantite + quantite

            dernier["entry"] = (
                ancienne_quantite * dernier["entry"]
                + quantite * prix_execution
            ) / nouvelle_quantite

            dernier["qty"] = nouvelle_quantite

        return frais_payes

    # ========================================================
    # 7. VENDRE DE L'OR
    # ========================================================

    def vendre(self, fraction, prix_execution):

        quantite_totale = self.quantite_or()

        if quantite_totale <= 0:
            return 0.0

        quantite_vendue = quantite_totale * fraction

        montant_brut = quantite_vendue * prix_execution

        frais_payes = montant_brut * self.frais

        self.cash += montant_brut - frais_payes

        # Vendre proportionnellement dans chaque lot
        nouveaux_lots = []

        for lot in self.lots:

            quantite_restante = (
                lot["qty"] * (1.0 - fraction)
            )

            if quantite_restante > 1e-10:

                nouveaux_lots.append({
                    "qty": quantite_restante,
                    "entry": lot["entry"]
                })

        self.lots = nouveaux_lots

        return frais_payes

    # ========================================================
    # 8. STEP : ACTION DE TRADING
    # ========================================================

    def step(self, action):

        if self.done:
            raise RuntimeError(
                "Épisode terminé. Appeler reset()."
            )

        action = float(
            np.asarray(action).reshape(-1)[0]
        )

        if not np.isfinite(action):
            raise ValueError("Action invalide")

        action = float(np.clip(action, -1.0, 1.0))

        # Valeur du portefeuille à l'instant t
        prix_actuel = float(
            self.close_prices[self.t]
        )

        equity_avant = self.equity(prix_actuel)

        # L'action est décidée après la clôture t.
        # L'ordre est exécuté à l'ouverture t+1.
        prochain_t = self.t + 1

        prix_open = float(
            self.open_prices[prochain_t]
        )

        frais_payes = 0.0

        # -----------------------------------------------
        # ACHAT
        # -----------------------------------------------

        if action > 0:

            prix_execution = (
                prix_open * (1.0 + self.slippage)
            )

            frais_payes = self.acheter(
                fraction=action,
                prix_execution=prix_execution
            )

        # -----------------------------------------------
        # VENTE
        # -----------------------------------------------

        elif action < 0:

            prix_execution = (
                prix_open * (1.0 - self.slippage)
            )

            frais_payes = self.vendre(
                fraction=-action,
                prix_execution=prix_execution
            )

        # -----------------------------------------------
        # PASSAGE À LA BOUGIE SUIVANTE
        # -----------------------------------------------

        self.t = prochain_t
        self.steps += 1

        nouveau_prix = float(
            self.close_prices[self.t]
        )

        equity_apres = self.equity(nouveau_prix)

        # -----------------------------------------------
        # REWARD
        # -----------------------------------------------

        # Reward logarithmique fondée sur l'equity
        reward = float(
            np.log(
                max(equity_apres, 1e-12)
                / max(equity_avant, 1e-12)
            )
        )

        # -----------------------------------------------
        # FIN D'ÉPISODE
        # -----------------------------------------------

        terminated = equity_apres <= 0.0

        limite_donnees = self.t >= self.fin - 1

        limite_steps = (
            self.max_episode_steps is not None
            and self.steps >= self.max_episode_steps
        )

        truncated = bool(
            limite_donnees or limite_steps
        )

        self.done = bool(terminated or truncated)

        # -----------------------------------------------
        # INFORMATIONS DE SUIVI
        # -----------------------------------------------

        info = {
            "t": self.t,
            "action": action,
            "cash": float(self.cash),
            "gold_value": float(
                self.quantite_or() * nouveau_prix
            ),
            "equity": float(equity_apres),
            "fees": float(frais_payes),
            "n_positions": len(self.lots)
        }

        return (
            self.observation(),
            reward,
            bool(terminated),
            truncated,
            info
        )


# ============================================================
# 9. TEST DE L'ENVIRONNEMENT
# ============================================================

if __name__ == "__main__":

    from stable_baselines3.common.env_checker import (
        check_env
    )

    # Charger les données XAUUSDT
    features, open_prices, close_prices = charger_marche()

    n = len(features)
    fin_train = int(n * 0.70)

    env = TradingEnvSAC(
        features=features,
        open_prices=open_prices,
        close_prices=close_prices,
        debut=WINDOW - 1,
        fin=fin_train,
        capital_initial=10000.0,
        frais=0.001,
        slippage=0.0005,
        max_positions=20,
        max_episode_steps=10,
        random_start=False
    )

    # Vérification de compatibilité SB3
    check_env(env, warn=True)

    print("\nGymnasium / SB3 : OK")

    observation, info = env.reset(seed=42)

    print("\n=== OBSERVATIONS ===")

    for nom, valeur in observation.items():
        print(nom, ":", valeur.shape)

    # Test achat
    obs, reward, terminated, truncated, info = env.step(
        np.array([0.5], dtype=np.float32)
    )

    print("\n=== APRÈS ACHAT 50 % ===")
    print("Cash :", info["cash"])
    print("Valeur or :", info["gold_value"])
    print("Equity :", info["equity"])
    print("Reward :", reward)
    print("Positions :", info["n_positions"])

    # Test vente
    obs, reward, terminated, truncated, info = env.step(
        np.array([-0.25], dtype=np.float32)
    )

    print("\n=== APRÈS VENTE 25 % ===")
    print("Cash :", info["cash"])
    print("Valeur or :", info["gold_value"])
    print("Equity :", info["equity"])
    print("Reward :", reward)

    print("\nENVIRONNEMENT : TEST TERMINÉ")
