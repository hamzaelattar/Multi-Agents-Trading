import numpy as np
import torch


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
