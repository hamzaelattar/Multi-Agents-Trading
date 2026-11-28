
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
import math


class PositionEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder chaque position : quantité et prix d'achat
        self.phi = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

    def forward(self, positions_batch):

        encoded_batch = []

        for positions in positions_batch:

            # Aucune position ouverte
            if positions.shape[0] == 0:
                encoded = positions.new_zeros(32)
            else:
                # Encoder les positions puis les regrouper
                encoded = self.phi(positions).sum(dim=0)

            encoded_batch.append(encoded)

        return torch.stack(encoded_batch, dim=0)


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




def build_portfolio_state(portfolio, current_price):

    cash = portfolio["cash"]
    gold = portfolio["gold_quantity"]

    if current_price <= 0:
        raise ValueError("Le prix doit être positif.")

    # 1. Calculer la valeur actuelle de l'or
    gold_value = gold * current_price

    # 2. Calculer le bilan total
    equity = cash + gold_value

    if equity <= 0:
        raise ValueError("Le bilan doit être positif.")

    # 3. Construire les 5 valeurs sans normalisation
    portfolio_state = torch.tensor([
        cash,
        gold,
        current_price,
        gold_value,
        equity
    ], dtype=torch.float32)

    return portfolio_state


def transition(portfolio, action, close_t, open_next,
               close_next, fee=0.0001, slippage=0.0001,
               timestamp=None):

    if min(close_t, open_next, close_next) <= 0:
        raise ValueError("Les prix doivent être positifs.")

    if fee < 0 or not (0 <= slippage < 1):
        raise ValueError("Frais ou slippage invalides.")

    # 1. Récupérer le portefeuille
    cash = portfolio["cash"]
    gold = portfolio["gold_quantity"]
    positions = portfolio["positions"]

    # 2. Bilan avant la transaction
    old_equity = cash + gold * close_t

    if old_equity <= 0:
        raise ValueError("Le bilan doit être positif.")

    # 3. Limiter l'action
    action = float(np.clip(action, -1, 1))

    transaction = None

    # 4. ACHAT : pourcentage du cash disponible
    if action > 0 and cash > 1e-10:

        budget = cash * action

        price = open_next * (1 + slippage)

        # Quantité achetée, frais inclus dans le budget
        quantity = budget / (price * (1 + fee))

        fees = quantity * price * fee

        # Enregistrer séparément cette nouvelle position
        positions.append({
            "quantity": quantity,
            "buy_price": price
        })

        # Mise à jour du portefeuille
        cash -= quantity * price + fees
        gold += quantity

        transaction = {
            "type": "BUY",
            "quantity": quantity,
            "price": price,
            "fees": fees,
            "timestamp": timestamp
        }

    # 5. VENTE : pourcentage de l'or possédé
    elif action < 0 and gold > 1e-10:

        quantity = gold * abs(action)

        price = open_next * (1 - slippage)

        fees = quantity * price * fee

        # Vendre les positions de la plus ancienne à la plus récente (FIFO)
        remaining = quantity

        while remaining > 1e-10:

            oldest = positions[0]
            sold = min(oldest["quantity"], remaining)

            oldest["quantity"] -= sold
            remaining -= sold

            # Supprimer les positions entièrement vendues
            if oldest["quantity"] <= 1e-10:
                positions.pop(0)

        # Mise à jour du portefeuille
        cash += quantity * price - fees
        gold = sum(p["quantity"] for p in positions)

        transaction = {
            "type": "SELL",
            "quantity": quantity,
            "price": price,
            "fees": fees,
            "timestamp": timestamp
        }

    # 6. Valeur actuelle de l'or
    gold = sum(p["quantity"] for p in positions)
    gold_value = gold * close_next

    # 7. Nouveau bilan total
    new_equity = cash + gold_value

    # 8. Reward pour PPO
    reward = np.log(
        max(new_equity, 1e-12) / old_equity
    )

    # 9. Sauvegarder le portefeuille
    portfolio["cash"] = max(0.0, cash)
    portfolio["gold_quantity"] = max(0.0, gold)
    portfolio["gold_price"] = close_next
    portfolio["gold_value"] = gold_value
    portfolio["equity"] = new_equity
    portfolio["positions"] = positions

    # 10. Enregistrer la transaction
    if transaction is not None:
        portfolio["transactions"].append(transaction)

    return portfolio, float(reward)



class PPOBuffer:

    def __init__(self):
        self.data = []

    def add(self, window, portfolio_state, positions_batch,
            raw_action, log_prob, value, reward, done):

        experience = {
            "window": window.detach().clone(),
            "portfolio": portfolio_state.detach().clone(),
            "positions": positions_batch[0].detach().cpu().clone(),
            "raw_action": raw_action.detach().clone(),
            "log_prob": log_prob.detach().clone(),
            "value": value.detach().clone(),
            "reward": float(reward),
            "done": bool(done)
        }

        self.data.append(experience)

    def clear(self):
        self.data.clear()



def compute_gae(buffer, last_value=0.0,
                gamma=0.99, gae_lambda=0.95):

    # 1. Récupérer les expériences
    data = buffer.data
    n = len(data)

    # 2. Préparer les résultats
    advantages = np.zeros(n, dtype=np.float32)
    returns = np.zeros(n, dtype=np.float32)

    gae = 0.0
    next_value = float(last_value)

    # 3. Parcourir les expériences à l'envers
    for t in reversed(range(n)):

        reward = data[t]["reward"]
        value = data[t]["value"].item()
        done = data[t]["done"]

        # 4. Vérifier si l'épisode continue
        mask = 1.0 - float(done)

        # 5. Erreur de prédiction du Critic
        delta = reward + gamma * next_value * mask - value

        # 6. Calculer l'Advantage
        gae = delta + gamma * gae_lambda * mask * gae

        advantages[t] = gae

        # 7. Cible pour entraîner le Critic
        returns[t] = gae + value

        next_value = value

    return (
        torch.tensor(advantages),
        torch.tensor(returns)
    )



def update_ppo(model, optimizer, buffer, advantages, returns,
               clip_eps=0.2, epochs=4, mini_batch_size=64):

    device = next(model.parameters()).device

    if not buffer.data:
        raise ValueError("Le PPOBuffer est vide.")

    # 1. Récupérer les expériences collectées
    windows = torch.cat(
        [e["window"] for e in buffer.data], dim=0
    ).to(device)

    portfolios = torch.cat(
        [e["portfolio"] for e in buffer.data], dim=0
    ).to(device)

    raw_actions = torch.cat(
        [e["raw_action"] for e in buffer.data], dim=0
    ).to(device)

    old_log_probs = torch.cat(
        [e["log_prob"] for e in buffer.data], dim=0
    ).to(device)

    advantages = advantages.to(device)
    returns = returns.to(device)

    n = len(buffer.data)

    # A SUPPRIMER 
    advantages = (
        (advantages - advantages.mean())
        / (advantages.std(unbiased=False) + 1e-8)
    )



    # 3. Entraîner plusieurs époques
    for epoch in range(epochs):

        # Mélanger les indices à chaque époque
        indices = torch.randperm(n, device=device)

        # 4. Former les mini-batches
        for start in range(0, n, mini_batch_size):

            batch_idx = indices[start:start + mini_batch_size]

            # Sélectionner les données du mini-batch
            batch_windows = windows[batch_idx]
            batch_portfolios = portfolios[batch_idx]
            batch_positions = [
                buffer.data[i]["positions"].to(device)
                for i in batch_idx.tolist()
            ]
            batch_raw_actions = raw_actions[batch_idx]
            batch_old_log_probs = old_log_probs[batch_idx]
            batch_advantages = advantages[batch_idx]
            batch_returns = returns[batch_idx]

            # 5. Recalculer H avec les poids actuels du LSTM
            mean, std, values = model(
                batch_windows,
                batch_portfolios,
                batch_positions
            )

            # 6. Nouvelle distribution
            dist = Normal(mean, std)

            # 7. Log-probabilité des ANCIENNES actions
            correction = 2 * (
                math.log(2)
                - batch_raw_actions
                - F.softplus(-2 * batch_raw_actions)
            )

            new_log_probs = (
                dist.log_prob(batch_raw_actions) - correction
            ).sum(dim=1)

            # 8. Ratio PPO
            ratio = torch.exp(
                new_log_probs - batch_old_log_probs
            )

            # 9. Loss Actor
            surr1 = ratio * batch_advantages

            surr2 = torch.clamp(
                ratio,
                1 - clip_eps,
                1 + clip_eps
            ) * batch_advantages

            actor_loss = -torch.min(surr1, surr2).mean()

            # 10. Loss Critic
            critic_loss = (
                (values.squeeze(1) - batch_returns) ** 2
            ).mean()

            # 11. Loss totale

            # CORRECTION : la loss totale est la somme des deux pertes PLUS ENTROPIE 
            loss = actor_loss +  critic_loss

            # 12. Mettre à jour les poids
            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=0.5
            )

            optimizer.step()

    return actor_loss.item(), critic_loss.item()


class TradingEnv:

    def __init__(self, features, opens, closes,
                 start=49, end=None):

        self.features = features
        self.opens = opens
        self.closes = closes

        self.start = start
        self.end = len(features) - 1 if end is None else end

        assert features.shape[1] == 33
        assert len(features) == len(opens) == len(closes)
        assert 49 <= self.start < self.end < len(features)

    # 1. Démarrer un épisode
    def reset(self):

        self.t = self.start

        self.portfolio = {
            "cash": 10000.0,
            "gold_quantity": 0.0,
            "gold_price": float(self.closes[self.t]),
            "gold_value": 0.0,
            "equity": 10000.0,
            "positions": [],
            "transactions": []
        }

        return self.get_observation()

    # 2. Construire l'observation actuelle
    def get_observation(self):

        window = self.features[self.t-49:self.t+1]

        portfolio_state = build_portfolio_state(
            self.portfolio,
            self.closes[self.t]
        )

        window = torch.tensor(
            window, dtype=torch.float32
        ).unsqueeze(0)

        portfolio_state = portfolio_state.unsqueeze(0)

        # Positions actuellement ouvertes : quantité et prix d'achat
        positions = torch.tensor(
            [
                [p["quantity"], p["buy_price"]]
                for p in self.portfolio["positions"]
            ],
            dtype=torch.float32
        ).reshape(-1, 2)

        positions_batch = [positions]

        return window, portfolio_state, positions_batch

    # 3. Exécuter une action PPO
    def step(self, action):

        if self.t >= self.end:
            raise RuntimeError("Épisode terminé : utiliser reset().")

        # Exécuter la transaction sur la bougie suivante
        self.portfolio, reward = transition(
            portfolio=self.portfolio,
            action=action,
            close_t=self.closes[self.t],
            open_next=self.opens[self.t+1],
            close_next=self.closes[self.t+1]
        )

        # Passer à la bougie suivante
        self.t += 1

        # Vérifier la fin de l'épisode
        done = self.t >= self.end

        # Nouvelle observation
        next_window, next_portfolio, next_positions = self.get_observation()

        return next_window, next_portfolio, next_positions, reward, done


def train_ppo(model, env, total_updates=100, rollout_steps=512):

    device = next(model.parameters()).device

    optimizer = torch.optim.Adam(
        model.parameters(), lr=3e-4
    )

    buffer = PPOBuffer()

    window, portfolio, positions = env.reset()

    for update in range(total_updates):

        # 1. Collecter 512 expériences chronologiquement
        for step in range(rollout_steps):

            window_device = window.to(device)
            portfolio_device = portfolio.to(device)
            positions_device = [p.to(device) for p in positions]

            # Action avec la politique actuelle
            action, raw_action, log_prob, value = model.act(
                window_device, portfolio_device, positions_device
            )

            # Exécuter l'action et obtenir le reward
            next_window, next_portfolio, next_positions, reward, done = env.step(
                action.item()
            )

            # Enregistrer l'expérience
            buffer.add(
                window_device,
                portfolio_device,
                positions_device,
                raw_action,
                log_prob,
                value,
                reward,
                done
            )

            if done:
                window, portfolio, positions = env.reset()
            else:
                window, portfolio, positions = (
                    next_window, next_portfolio, next_positions
                )

        # 2. Estimer la valeur du prochain état
        with torch.no_grad():

            if done:
                last_value = 0.0
            else:
                _, _, next_value = model(
                    window.to(device),
                    portfolio.to(device),
                    [p.to(device) for p in positions]
                )
                last_value = next_value.item()

        # 3. Calculer GAE UNE SEULE FOIS
        advantages, returns = compute_gae(
            buffer,
            last_value=last_value
        )

        # 4. Entraîner PPO sur des mini-batches aléatoires
        actor_loss, critic_loss = update_ppo(
            model,
            optimizer,
            buffer,
            advantages,
            returns,
            epochs=4,
            mini_batch_size=64
        )

        # 5. Vider les anciennes expériences
        buffer.clear()

        print(
            f"Update {update + 1} | "
            f"Actor loss: {actor_loss:.6f} | "
            f"Critic loss: {critic_loss:.6f}"
        )

    return model
