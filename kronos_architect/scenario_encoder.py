
import torch
import torch.nn as nn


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


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    model = ScenarioEncoder()

    # Deux exemples
    scenarios = torch.rand(2, 20, 50, 6)

    market = torch.rand(2, 256, 5)

    h_scenarios = model(scenarios, market)

    print("Market :", market.shape)

    print("Scenarios :", scenarios.shape)

    print("Output :", h_scenarios.shape)

    assert h_scenarios.shape == (2, 64)

    print("\nSCENARIO ENCODER : OK")
