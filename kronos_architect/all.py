"""Fonctions et classes des modules de kronos_architect."""

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch.utils.data import Dataset


# dataset.py

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "Data_binance"
    / "DataBinance2025_2026.csv"
)

WINDOW = 256

FEATURE_COLUMNS = [
    "open", "high", "low", "close", "volume"
]

N_FEATURES = len(FEATURE_COLUMNS)



class DatasetKronos(Dataset):

    def __init__(self, features, timestamps,
                 open_prices, close_prices, debut, fin):

        self.features = features
        self.timestamps = timestamps
        self.open_prices = open_prices
        self.close_prices = close_prices

        self.debut = debut
        self.fin = fin

        self.premier_t = debut + WINDOW - 1

        self.indices = np.arange(self.premier_t, fin)

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, index):

        t = int(self.indices[index])

        start = t - WINDOW + 1

        return {
            "market": torch.tensor(
                self.features[start:t + 1],
                dtype=torch.float32
            ),

            "timestamps": self.timestamps.iloc[start:t + 1],

            "t": t
        }



def charger_datasets():

    df = pd.read_csv(
        DATA_PATH,
        usecols=["timestamp", "symbol", *FEATURE_COLUMNS]
    )

    # Conversion des timestamps
    dates = pd.to_datetime(
        df["timestamp"], utc=True, errors="raise"
    )

    if not dates.diff().iloc[1:].eq(
        pd.Timedelta(minutes=1)
    ).all():
        raise ValueError("Continuité M1 non respectée.")

    # Données OHLCV
    features = df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    if (features[:, 4] < 0).any():
        raise ValueError("Volumes invalides.")

    open_prices = df["open"].to_numpy(dtype=np.float64)
    close_prices = df["close"].to_numpy(dtype=np.float64)

    # Timestamps Unix en millisecondes
    timestamps = dates

    # Découpage chronologique
    n = len(df)

    fin_train = int(n * 0.70)
    fin_validation = int(n * 0.80)

    args = (
        features,
        timestamps,
        open_prices,
        close_prices
    )

    train = DatasetKronos(*args, 0, fin_train)

    validation = DatasetKronos(
        *args, fin_train, fin_validation
    )

    test = DatasetKronos(*args, fin_validation, n)

    if min(len(train), len(validation), len(test)) < 2:
        raise ValueError("Données insuffisantes.")

    return train, validation, test


# enviromnent.py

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


# kronos_encoder.py

KRONOS_PATH = Path(__file__).resolve().parent / "Kronos"


PRED_LEN = 50

N_SCENARIOS = 20

LATENT_DIM = 512

MAX_CONTEXT = 512


class KronosEncoder:

    def __init__(self, device=None):
        kronos_path = str(KRONOS_PATH)
        if kronos_path not in sys.path:
            sys.path.insert(0, kronos_path)
        from model import Kronos, KronosTokenizer

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = KronosTokenizer.from_pretrained(
            "NeoQuasar/Kronos-Tokenizer-base"
        ).to(self.device)

        self.model = Kronos.from_pretrained(
            "NeoQuasar/Kronos-small"
        ).to(self.device)

        # Mode evaluation
        self.tokenizer.eval()
        self.model.eval()

        # Geler les poids
        self.tokenizer.requires_grad_(False)
        self.model.requires_grad_(False)




    def preparer(self, market, timestamps):
        from model.kronos import calc_time_stamps

        x = torch.as_tensor(
            market,
            dtype=torch.float32,
            device=self.device
        )

        # Amount estime = Volume x Prix OHLC moyen
        amount = (
            x[:, 4:5] *
            x[:, :4].mean(dim=1, keepdim=True)
        )

        # (256, 5) -> (256, 6)
        x = torch.cat([x, amount], dim=-1)

        # Normalisation utilisee par Kronos
        mean = x.mean(dim=0)

        std = x.std(dim=0, unbiased=False) + 1e-5

        x = ((x - mean) / std).clamp(-5, 5)

        # Dates historiques
        dates = pd.Series(
            pd.to_datetime(timestamps, utc=True)
        ).reset_index(drop=True)

        # Dates futures
        dates_futures = pd.Series(
            pd.date_range(
                start=dates.iloc[-1] + pd.Timedelta(minutes=1),
                periods=PRED_LEN,
                freq="min"
            )
        )

        # Encodage temporel officiel de Kronos
        x_stamp = torch.tensor(
            calc_time_stamps(dates).to_numpy(),
            dtype=torch.float32,
            device=self.device
        )

        y_stamp = torch.tensor(
            calc_time_stamps(dates_futures).to_numpy(),
            dtype=torch.float32,
            device=self.device
        )

        return (
            x.unsqueeze(0),
            x_stamp.unsqueeze(0),
            y_stamp.unsqueeze(0),
            mean,
            std
        )




    @torch.no_grad()
    def extraire_latent(self, x, x_stamp):

        tokens = self.tokenizer.encode(
            x, half=True
        )

        _, context = self.model.decode_s1(
            tokens[0],
            tokens[1],
            x_stamp
        )

        # Representation de la derniere bougie
        latent = context[0, -1, :]

        return latent




    @torch.no_grad()
    def generer_scenarios(
        self, x, x_stamp, y_stamp, mean, std
    ):

        from model.kronos import auto_regressive_inference

        # Repeter le meme historique 20 fois
        x = x.repeat(N_SCENARIOS, 1, 1)

        x_stamp = x_stamp.repeat(
            N_SCENARIOS, 1, 1
        )

        y_stamp = y_stamp.repeat(
            N_SCENARIOS, 1, 1
        )

        predictions = auto_regressive_inference(
            self.tokenizer,
            self.model,
            x,
            x_stamp,
            y_stamp,
            max_context=MAX_CONTEXT,
            pred_len=PRED_LEN,
            clip=5,
            T=1.0,
            top_k=0,
            top_p=0.9,
            sample_count=1,
            verbose=False
        )

        # Conserver uniquement les bougies futures
        scenarios = torch.as_tensor(
            predictions[:, -PRED_LEN:, :],
            dtype=torch.float32,
            device=self.device
        )

        # Denormalisation
        scenarios = scenarios * std + mean

        return scenarios


    # ========================================================
    # 6. ENCODAGE COMPLET
    # ========================================================

    @torch.no_grad()
    def encode(self, market, timestamps):

        x, x_stamp, y_stamp, mean, std = self.preparer(
            market, timestamps
        )

        latent = self.extraire_latent(
            x, x_stamp
        )

        scenarios = self.generer_scenarios(
            x, x_stamp, y_stamp, mean, std
        )

        return latent.cpu(), scenarios.cpu()


# deepsets.py

class DeepSetsPositions(nn.Module):

    def __init__(self):
        super().__init__()

        self.phi = nn.Sequential(
            nn.Linear(2, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU()
        )

        # Réseau après l'agrégation
        self.rho = nn.Sequential(
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, 64)
        )
    def forward(self, positions, mask):


        h = self.phi(positions)


        h = h * mask.unsqueeze(-1).to(h.dtype) # ( 1 , 3 , 64))


        h = h.sum(dim=1) # (1 ,64)


        h_positions = self.rho(h)


        a_des_positions = mask.any(
            dim=1, keepdim=True
        )

        h_positions = torch.where(
            a_des_positions,
            h_positions,
            torch.zeros_like(h_positions)
        )

        return h_positions


# scenario_encoder.py

class ScenarioEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        # Encodage temporel de chaque scenario
        self.gru = nn.GRU(
            input_size=6,
            hidden_size=64,
            batch_first=True
        )

        # Attention entre les scenarios
        self.attention = nn.MultiheadAttention(
            embed_dim=64,
            num_heads=4,
            batch_first=True
        )

        self.norm = nn.LayerNorm(64)

        # Attention Pooling
        self.pool = nn.Linear(64, 1)


    def forward(self, scenarios, market):

        # ====================================================
        # 1. NORMALISATION DES SCENARIOS
        # ====================================================

        amount = (
            market[..., 4:5]
            * market[..., :4].mean(dim=-1, keepdim=True)
        )

        history = torch.cat(
            [market, amount], dim=-1
        )

        mean = history.mean(dim=1)[:, None, None, :]

        std = (
            history.std(dim=1, unbiased=False)
            [:, None, None, :] + 1e-5
        )

        x = (scenarios - mean) / std


        # ====================================================
        # 2. TEMPORAL ENCODER
        # ====================================================

        B, N, T, F = x.shape

        # (B, 20, 50, 6) -> (B*20, 50, 6)
        x = x.reshape(B * N, T, F)

        _, h = self.gru(x)

        # Representation de chaque scenario
        # (B, 20, 64)
        h = h[-1].reshape(B, N, 64)


        # ====================================================
        # 3. SCENARIO ATTENTION
        # ====================================================

        attention, _ = self.attention(
            h, h, h,
            need_weights=False
        )

        h = self.norm(h + attention)


        # ====================================================
        # 4. ATTENTION POOLING
        # ====================================================

        weights = torch.softmax(
            self.pool(h), dim=1
        )

        # (B, 20, 64) -> (B, 64)
        h_scenarios = (weights * h).sum(dim=1)

        return h_scenarios


# state_builder.py

STATE_DIM = 644


class StateBuilder(nn.Module):

    def __init__(self, capital_initial=10000.0):

        super().__init__()

        self.capital_initial = capital_initial

        self.deepsets = DeepSetsPositions()

        self.scenario_encoder = ScenarioEncoder()


    def forward(
        self,
        market,
        latent,
        scenarios,
        portfolio,
        positions,
        mask
    ):

        # 1. ENCODAGE DES SCENARIOS
        # (B, 20, 50, 6) -> (B, 64)

        h_scenarios = self.scenario_encoder(
            scenarios, market
        )


        # 2. NORMALISATION DES POSITIONS

        current_price = portfolio[:, 3:4]

        positions_norm = torch.stack([
            positions[:, :, 0] / self.capital_initial,

            positions[:, :, 1] / current_price - 1

        ], dim=-1)


        # 3. ENCODAGE DES POSITIONS
        # (B, 20, 2) -> (B, 64)

        h_positions = self.deepsets(
            positions_norm,
            mask.bool()
        )


        # 4. NORMALISATION DU PORTEFEUILLE

        portfolio_norm = torch.cat([

            portfolio[:, :3] / self.capital_initial,

            current_price / market[:, 0, 3:4] - 1

        ], dim=-1)


        # 5. CONCATENATION
        # 512 + 64 + 64 + 4 = 644

        state = torch.cat([

            latent,

            h_scenarios,

            h_positions,

            portfolio_norm

        ], dim=-1)

        return state


# vae.py

class VAE(nn.Module):

    def __init__(self, input_dim=512, latent_dim=32):

        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU()
        )

        # Mean et Log Variance
        self.mu = nn.Linear(128, latent_dim)

        self.logvar = nn.Linear(128, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, input_dim)
        )


    def encode(self, x):

        h = self.encoder(x)

        mu = self.mu(h)

        logvar = self.logvar(h).clamp(-10, 10)

        return mu, logvar


    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)

        epsilon = torch.randn_like(std)

        z = mu + epsilon * std

        return z


    def forward(self, x):

        mu, logvar = self.encode(x)

        z = self.reparameterize(mu, logvar)

        reconstruction = self.decoder(z)

        return reconstruction, mu, logvar


    @torch.no_grad()
    def ood_score(self, x):

        mu, _ = self.encode(x)

        reconstruction = self.decoder(mu)

        score = (
            (x - reconstruction).square().mean(dim=-1)
        )

        return score


# ============================================================
# LOSS FUNCTION
# ============================================================

def vae_loss(x, reconstruction, mu, logvar, beta=1.0):

    reconstruction_loss = (
        (x - reconstruction).square().sum(dim=-1).mean()
    )

    kl_loss = -0.5 * (
        1 + logvar - mu.square() - logvar.exp()
    ).sum(dim=-1).mean()

    return reconstruction_loss + beta * kl_loss


# qrdqn_agent.py

N_QUANTILES = 32

ACTIONS = [-1, 0, 1]  # SELL, HOLD, BUY


# ============================================================
# CUSTOM FEATURE EXTRACTOR
# ============================================================

class TradingFeatureExtractor(BaseFeaturesExtractor):

    def __init__(self, observation_space):

        super().__init__(
            observation_space,
            features_dim=STATE_DIM
        )

        self.state_builder = StateBuilder()

    def forward(self, observations):

        state = self.state_builder(
            observations["market"],
            observations["latent"],
            observations["scenarios"],
            observations["portfolio"],
            observations["positions"],
            observations["position_mask"]
        )

        return state


# ============================================================
# QR-DQN AGENT
# ============================================================

def create_qrdqn(env, device="auto"):
    from sb3_contrib import QRDQN

    model = QRDQN(
        policy="MultiInputPolicy",
        env=env,

        policy_kwargs={
            "features_extractor_class":
                TradingFeatureExtractor,

            "net_arch": [256, 128],
            "n_quantiles": N_QUANTILES
        },

        learning_rate=1e-4,
        buffer_size=10_000,
        batch_size=64,
        learning_starts=1_000,

        gamma=0.99,

        train_freq=4,
        gradient_steps=1,

        target_update_interval=1_000,

        exploration_fraction=0.20,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,

        device=device,
        verbose=1
    )

    return model


# ============================================================
# EXTRACT QUANTILES
# ============================================================

@torch.no_grad()
def get_quantiles(model, observation):

    obs_tensor, _ = model.policy.obs_to_tensor(
        observation
    )

    quantiles = model.quantile_net(obs_tensor)

    return quantiles


# cvar.py

ALPHA = 0.05
RISK_AVERSION = 0.30


def compute_cvar(quantiles, alpha=ALPHA):

    if not 0 < alpha <= 1:
        raise ValueError("Alpha doit etre dans ]0, 1].")

    N = quantiles.shape[1]

    # Bornes inferieures des intervalles
    lower = torch.arange(
        N,
        device=quantiles.device,
        dtype=quantiles.dtype
    ) / N

    # Poids des quantiles dans la queue inferieure
    weights = torch.clamp(
        alpha - lower,
        min=0.0,
        max=1.0 / N
    ) / alpha

    # (B, N, 3) -> (B, 3)
    cvar = (
        quantiles * weights.view(1, N, 1)
    ).sum(dim=1)

    return cvar


def compute_risk_scores(
    quantiles,
    alpha=ALPHA,
    risk_aversion=RISK_AVERSION
):

    # (B, 3)
    expected_returns = quantiles.mean(dim=1)

    # (B, 3)
    cvar = compute_cvar(quantiles, alpha)

    # (B, 3)
    scores = (
        (1 - risk_aversion) * expected_returns
        + risk_aversion * cvar
    )

    return expected_returns, cvar, scores


@torch.no_grad()
def select_action(
    model,
    observation,
    alpha=ALPHA,
    risk_aversion=RISK_AVERSION
):

    # (1, 32, 3)
    quantiles = get_quantiles(model, observation)

    expected_returns, cvar, scores = (
        compute_risk_scores(
            quantiles,
            alpha,
            risk_aversion
        )
    )

    # Selection de la meilleure action
    action_index = scores[0].argmax().item()

    direction = ACTIONS[action_index]

    return {
        "action_index": action_index,
        "direction": direction,
        "expected_return":
            expected_returns[0, action_index].item(),
        "cvar": cvar[0, action_index].item(),
        "risk_score": scores[0, action_index].item()
    }


# sac_agent.py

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
