import numpy as np
import torch


DEFAULT_FEE = 0.0001
DEFAULT_SLIPPAGE = 0.0001


def build_portfolio_state(portfolio, current_price):

    cash = portfolio["cash"]

    if current_price <= 0:
        raise ValueError("Le prix doit être positif.")

    # 1. Calculer la valeur actuelle de l'or
    gold_value = portfolio["gold_value"] * (
        current_price / portfolio["gold_price"]
    )

    # 2. Calculer le bilan total
    equity = cash + gold_value

    if equity <= 0:
        raise ValueError("Le bilan doit être positif.")

    # 3. Construire les 5 valeurs du portefeuille
    portfolio_state = torch.tensor([
        cash,
        gold_value / equity,
        current_price,
        gold_value,
        equity
    ], dtype=torch.float32)

    return portfolio_state


def transition(portfolio, action, close_t, open_next,
               close_next, fee=DEFAULT_FEE, slippage=DEFAULT_SLIPPAGE,
               timestamp=None):

    if min(close_t, open_next, close_next) <= 0:
        raise ValueError("Les prix doivent être positifs.")

    if fee < 0 or not (0 <= slippage < 1):
        raise ValueError("Frais ou slippage invalides.")

    # 1. Récupérer le portefeuille
    cash = portfolio["cash"]
    gold_value = portfolio["gold_value"]
    gold_price = portfolio["gold_price"]
    positions = portfolio["positions"]

    # 2. Bilan avant la transaction
    old_equity = cash + gold_value * (close_t / gold_price)

    if old_equity <= 0:
        raise ValueError("Le bilan doit être positif.")

    # 3. Limiter l'action
    action = float(np.clip(action, -1, 1))

    # Valoriser les positions à l'ouverture avant de les échanger
    open_ratio = open_next / gold_price
    gold_value_open = 0.0

    for position in positions:
        position["gold_value"] *= open_ratio
        gold_value_open += position["gold_value"]

    transaction = None

    # 4. ACHAT : pourcentage du cash disponible
    if action > 0 and cash > 1e-10:

        budget = cash * action

        price = open_next * (1 + slippage)

        # Valeur payée pour l'or, frais inclus dans le budget
        bought_value = budget / (1 + fee)
        fees = bought_value * fee

        # Enregistrer séparément cette nouvelle position
        positions.append({
            "gold_value": bought_value * (open_next / price),
            "buy_price": price
        })

        # Mise à jour du portefeuille
        cash -= budget

        transaction = {
            "type": "BUY",
            "gold_value": bought_value,
            "price": price,
            "fees": fees,
            "timestamp": timestamp
        }

    # 5. VENTE : pourcentage de la valeur de l'or à l'ouverture
    elif action < 0 and gold_value_open > 0.0:

        value_to_sell = gold_value_open * abs(action)

        price = open_next * (1 - slippage)

        sold_value = value_to_sell * (price / open_next)
        fees = sold_value * fee

        # Vendre les positions de la plus ancienne à la plus récente (FIFO)
        remaining = value_to_sell

        if value_to_sell == gold_value_open:
            positions.clear()

        while positions and remaining > 0.0:
            oldest = positions[0]
            sold = min(oldest["gold_value"], remaining)

            oldest["gold_value"] -= sold
            remaining -= sold

            # Supprimer les positions entièrement vendues
            if oldest["gold_value"] == 0.0:
                positions.pop(0)

        # Mise à jour du portefeuille
        cash += sold_value - fees

        transaction = {
            "type": "SELL",
            "gold_value": sold_value,
            "price": price,
            "fees": fees,
            "timestamp": timestamp
        }

    # 6. Valeur de l'or à la clôture
    close_ratio = close_next / open_next
    gold_value = 0.0

    for position in positions:
        position["gold_value"] *= close_ratio
        gold_value += position["gold_value"]

    # 7. Nouveau bilan total
    new_equity = cash + gold_value

    # 8. Reward pour PPO
    reward = np.log(
        max(new_equity, 1e-12) / old_equity
    )

    # 9. Sauvegarder le portefeuille
    portfolio["cash"] = max(0.0, cash)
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
        self.fee = DEFAULT_FEE
        self.slippage = DEFAULT_SLIPPAGE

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

        # Positions actuellement ouvertes : valeur en dollars et prix d'achat
        positions = torch.tensor(
            [
                [p["gold_value"], p["buy_price"]]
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
            close_next=self.closes[self.t+1],
            fee=self.fee,
            slippage=self.slippage
        )

        # Passer à la bougie suivante
        self.t += 1

        # Vérifier la fin de l'épisode
        done = self.t >= self.end

        # Nouvelle observation
        next_window, next_portfolio, next_positions = self.get_observation()

        return next_window, next_portfolio, next_positions, reward, done
