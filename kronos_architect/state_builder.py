
import torch
import torch.nn as nn

from deepsets import DeepSetsPositions
from scenario_encoder import ScenarioEncoder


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


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    model = StateBuilder()

    market = torch.rand(2, 256, 5) + 1

    latent = torch.rand(2, 512)

    scenarios = torch.rand(2, 20, 50, 6) + 1

    portfolio = torch.tensor([
        [8000., 2000., 10000., 2.],
        [10000., 0., 10000., 2.]
    ])

    positions = torch.zeros(2, 20, 2)

    mask = torch.zeros(2, 20, dtype=torch.bool)

    positions[0, 0] = torch.tensor([2000., 1.9])

    mask[0, 0] = True

    state = model(
        market,
        latent,
        scenarios,
        portfolio,
        positions,
        mask
    )

    print("State :", state.shape)

    assert state.shape == (2, STATE_DIM)
    assert torch.isfinite(state).all()

    print("STATE BUILDER : OK")
