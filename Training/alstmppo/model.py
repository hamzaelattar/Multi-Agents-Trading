import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from ..position_encoder import PositionEncoder


class ALSTM_PPO(nn.Module):

    def __init__(self, n_features=33, hidden=128):
        super().__init__()

        # 1. LSTM
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            batch_first=True
        )

        # 2. Attention
        self.attention = nn.Linear(hidden, 1)

        # 3. DeepSets : positions ouvertes
        self.position_encoder = PositionEncoder()

        # 4. Actor : mean et log_std
        self.actor = nn.Sequential(
            nn.Linear(hidden + 5 + 32, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

        # 5. Critic : V(s)
        self.critic = nn.Sequential(
            nn.Linear(hidden + 5 + 32, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, window, portfolio, positions_batch):

        # 1. LSTM
        sequence, _ = self.lstm(window)

        # 2. Attention
        scores = self.attention(sequence)
        weights = torch.softmax(scores, dim=1)

        # 3. Représentation finale
        h = (sequence * weights).sum(dim=1)

        # 4. Encoder les positions avec DeepSets
        positions_h = self.position_encoder(positions_batch)

        # 5. Ajouter les 5 informations du portefeuille et DeepSets
        state = torch.cat([h, portfolio, positions_h], dim=1)

        # 5. Actor
        mean, log_std = self.actor(state).chunk(2, dim=1)
        std = torch.exp(torch.clamp(log_std, -5, 1))

        # 6. Critic
        value = self.critic(state)

        return mean, std, value

    @torch.no_grad()
    def act(self, window, portfolio, positions_batch):

        mean, std, value = self.forward(window, portfolio, positions_batch)

        # Distribution des actions
        dist = Normal(mean, std)

        raw_action = dist.sample()
        action = torch.tanh(raw_action)


        # a valider :

        correction = 2 * (
            math.log(2)
            - raw_action
            - F.softplus(-2 * raw_action)
        )

        log_prob = (
            dist.log_prob(raw_action) - correction
        ).sum(dim=1) # probabilite jai pas compris hh

        return action, raw_action, log_prob, value
