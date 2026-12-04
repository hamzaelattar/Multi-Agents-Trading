
import torch
from sb3_contrib import QRDQN
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor
)

from state_builder import StateBuilder


STATE_DIM = 644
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
