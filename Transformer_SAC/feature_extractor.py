import torch
from gymnasium import spaces

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .fusion import FusionTransformers
from .deepsets import DeepSetsPositions


class TradingFeatureExtractor(BaseFeaturesExtractor):

    def __init__(self, observation_space: spaces.Dict, inclure_horizon_60=False, checkpoint_dir=None):

        super().__init__(
            observation_space,
            features_dim=196
        )

        self.fusion = FusionTransformers(
            freeze_transformers=True,
            inclure_horizon_60=inclure_horizon_60,
            checkpoint_dir=checkpoint_dir,
        )

        self.deepsets = DeepSetsPositions()

    def forward(self, observations):

        market = observations["market"]
        portfolio = observations["portfolio"]
        positions = observations["positions"]
        mask = observations["position_mask"]

        h_fusion = self.fusion(market)

        h_positions = self.deepsets(positions, mask)

        state = torch.cat(
            [h_fusion, portfolio, h_positions],
            dim=-1
        )

        return state