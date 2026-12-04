
import torch

from qrdqn_agent import get_quantiles, ACTIONS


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
