class Buffer:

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
