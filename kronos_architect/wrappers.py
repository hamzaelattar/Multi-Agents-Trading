"""Spaces and observation adapters for the shared financial environment."""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.buffers import DictReplayBuffer, ReplayBuffer

from . import all as core


class TradingFeatureExtractor(core.TradingFeatureExtractor):
    def __init__(self, observation_space, capital_initial):
        super().__init__(observation_space)
        self.state_builder.capital_initial = capital_initial


class SplitEndFlags:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.terminated = np.zeros((self.buffer_size, self.n_envs), dtype=bool)
        self.truncated = np.zeros_like(self.terminated)

    def add(self, obs, next_obs, action, reward, done, infos):
        self.terminated[self.pos] = [info["terminated"] for info in infos]
        self.truncated[self.pos] = [info["truncated"] for info in infos]
        super().add(obs, next_obs, action, reward, done, infos)


class DirectionReplayBuffer(SplitEndFlags, DictReplayBuffer):
    pass


class SizingReplayBuffer(SplitEndFlags, ReplayBuffer):
    pass


def qrdqn_observation_space(trading_env):
    return spaces.Dict(
        {
            **trading_env.observation_space.spaces,
            "latent": spaces.Box(-np.inf, np.inf, (core.LATENT_DIM,), np.float32),
            "scenarios": spaces.Box(
                -np.inf, np.inf, (core.N_SCENARIOS, core.PRED_LEN, 6), np.float32
            ),
        }
    )


def qrdqn_observation(observation, cache, t):
    latent, scenarios = cache[t]
    return {**observation, "latent": latent, "scenarios": scenarios}


class AgentSpace(gym.Env):
    """Declare the SB3 spaces. The joint loop owns every reset and step."""

    def __init__(self, observation_space, action_space):
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, **kwargs):
        raise RuntimeError("Reset the shared TradingEnv through the joint loop.")

    def step(self, action):
        raise RuntimeError("Step the shared TradingEnv through the joint loop.")


def agent_spaces(trading_env):
    return (
        AgentSpace(qrdqn_observation_space(trading_env), spaces.Discrete(len(core.ACTIONS))),
        AgentSpace(
            spaces.Box(-np.inf, np.inf, (core.RISK_STATE_DIM,), np.float32),
            spaces.Box(0.0, 1.0, (1,), np.float32),
        ),
    )


def risk_observation(observation, signal, info, vae, capital):
    latent = torch.as_tensor(observation["latent"], device=next(vae.parameters()).device)
    score = vae.ood_score(latent.unsqueeze(0)).item()
    return core.build_risk_state(observation, signal, info["drawdown"], score, capital)


@dataclass(frozen=True)
class Decision:
    index: int
    direction: int
    expected_return: float
    cvar: float
    risk_state: np.ndarray
    fraction: float
    epsilon: float

    def action(self):
        return core.fuse_actions(self.direction, self.fraction)


def decide(qr, sac, vae, observation, info, capital, *, training):
    qr.policy.set_training_mode(False)
    quantiles = core.get_quantiles(qr, observation)
    expected, cvar, scores = core.compute_risk_scores(quantiles, qr.alpha, qr.risk_aversion)
    index = int(scores[0].argmax().item())
    epsilon = float(qr.exploration_rate) if training else 0.0
    if training and np.random.random() < epsilon:
        index = int(np.random.randint(len(core.ACTIONS)))
    signal = {
        "direction": core.ACTIONS[index],
        "expected_return": float(expected[0, index].item()),
        "cvar": float(cvar[0, index].item()),
    }
    state = risk_observation(observation, signal, info, vae, capital)
    fraction = core.get_fraction(sac, state, deterministic=not training)
    if not np.isfinite(fraction):
        raise ValueError("SAC a produit une fraction non finie.")
    # SAC.predict unscales its action to the Box(0, 1) declared by agent_spaces.
    fraction = float(np.clip(fraction, 0.0, 1.0))
    return Decision(index, **signal, risk_state=state, fraction=fraction, epsilon=epsilon)
