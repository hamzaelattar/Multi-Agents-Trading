"""One financial environment, one shared reward, two SB3 learners."""

import hashlib
import signal
from contextlib import contextmanager
from dataclasses import asdict

import numpy as np
import torch
from sb3_contrib import QRDQN
from sb3_contrib.common.utils import quantile_huber_loss
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure

from . import all as core
from . import mlflow_tracker as tracker
from .checkpoint_manager import JointCheckpoints, restore_rng, rng_state, writer_lock
from .train_vae import load_frozen_vae
from .validation import FinancialMetrics, evaluate, save_curve
from .wrappers import (
    Decision,
    DirectionReplayBuffer,
    SizingReplayBuffer,
    TradingFeatureExtractor,
    agent_spaces,
    decide,
    qrdqn_observation,
)


class RiskQRDQN(QRDQN):
    """Keep SB3-Contrib's QR-DQN update, with a CVaR-aware greedy target."""

    alpha = core.ALPHA
    risk_aversion = core.RISK_AVERSION

    @torch.no_grad()
    def bellman_targets(self, replay):
        quantiles = self.quantile_net_target(replay.next_observations)
        _, _, scores = core.compute_risk_scores(quantiles, self.alpha, self.risk_aversion)
        greedy = scores.argmax(dim=1).view(-1, 1, 1).expand(-1, self.n_quantiles, 1)
        next_quantiles = quantiles.gather(2, greedy).squeeze(2)
        discounts = replay.discounts if replay.discounts is not None else self.gamma
        return replay.rewards + (1 - replay.dones) * discounts * next_quantiles

    def train(self, gradient_steps, batch_size=64):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            replay = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            target = self.bellman_targets(replay)
            quantiles = self.quantile_net(replay.observations)
            actions = replay.actions.long().unsqueeze(-1).expand(-1, self.n_quantiles, 1)
            current = quantiles.gather(2, actions).squeeze(2)
            loss = quantile_huber_loss(current, target, sum_over_quantiles=True)
            self.policy.optimizer.zero_grad()
            loss.backward()
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
            losses.append(loss.item())
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates)
        self.logger.record("train/loss", np.mean(losses))


def _create_agents(env, config, device):
    qr_env, sac_env = agent_spaces(env)
    qr_options = config["qrdqn"].copy()
    alpha = qr_options.pop("alpha")
    risk_aversion = qr_options.pop("risk_aversion")
    qr = RiskQRDQN(
        "MultiInputPolicy",
        qr_env,
        policy_kwargs={
            "features_extractor_class": TradingFeatureExtractor,
            "features_extractor_kwargs": {"capital_initial": env.capital_initial},
            "net_arch": [256, 128],
            "n_quantiles": core.N_QUANTILES,
        },
        seed=config["run"]["seed"],
        device=device,
        replay_buffer_class=DirectionReplayBuffer,
        **qr_options,
    )
    qr.alpha, qr.risk_aversion = alpha, risk_aversion
    qr.exploration_rate = qr.exploration_schedule(1.0)
    sac = SAC(
        "MlpPolicy",
        sac_env,
        policy_kwargs={"net_arch": [256, 128]},
        seed=config["run"]["seed"],
        device=device,
        replay_buffer_class=SizingReplayBuffer,
        **config["sac"],
    )
    return qr, sac


@contextmanager
def _stop_at_boundary():
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    supported = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGBREAK"):
        supported.append(signal.SIGBREAK)
    old = {item: signal.signal(item, stop) for item in supported}
    try:
        yield lambda: stopped
    finally:
        for item, handler in old.items():
            signal.signal(item, handler)


class JointTrainer:
    def __init__(self, env, cache, qr, sac, vae, config):
        self.env, self.cache, self.qr, self.sac, self.vae = env, cache, qr, sac, vae
        self.config = config
        self.total = config["joint"]["total_timesteps"]
        self.step = 0
        self.episodes = 0
        self.observation = None
        self.info = None
        self.pending = None
        self.episode_metrics = FinancialMetrics(env.capital_initial)
        self.rollout = []
        self.best = float("-inf")
        self.last_validation = 0
        for agent in (qr, sac):
            agent.set_logger(configure(format_strings=[]))
            agent._total_timesteps = self.total

    def _choose(self, observation, info):
        return decide(self.qr, self.sac, self.vae, observation, info, self.env.capital_initial, training=True)

    def _reset(self):
        seed = self.config["run"]["seed"] if not self.step else None
        observation, self.info = self.env.reset(seed=seed)
        self.observation = qrdqn_observation(observation, self.cache, self.info["t"])
        self.pending = self._choose(self.observation, self.info)
        self.episode_metrics = FinancialMetrics(self.env.capital_initial)

    def advance(self):
        if self.env.done:
            self._reset()
        choice = self.pending
        raw_next, reward, terminated, truncated, info = self.env.step(choice.action())
        done = terminated or truncated
        next_observation = qrdqn_observation(raw_next, self.cache, info["t"])
        self.step += 1
        self.episodes += int(done)
        for agent in (self.qr, self.sac):
            agent.num_timesteps = self.step
            agent._episode_num = self.episodes
            agent._update_current_progress_remaining(self.step, self.total)
        self.qr._on_step()

        # Draw t+1 once and execute that exact decision on the next call, even after updates.
        next_choice = None if done else self._choose(next_observation, info)
        next_risk = np.zeros_like(choice.risk_state) if done else next_choice.risk_state
        scaled = self.sac.policy.scale_action(np.array([[choice.fraction]], dtype=np.float32))
        # At a split boundary there is no tradable successor. Keep both flags for
        # diagnostics, but mask the bootstrap for either flag in both SB3 buffers.
        flags = [{"terminated": terminated, "truncated": truncated, "TimeLimit.truncated": False}]
        rewards, dones = np.array([reward], dtype=np.float32), np.array([done])
        self.qr.replay_buffer.add(
            self.observation, next_observation, np.array([[choice.index]]), rewards, dones, flags
        )
        self.sac.replay_buffer.add(
            choice.risk_state[None, :], next_risk[None, :], scaled, rewards, dones, flags
        )
        self.observation, self.info, self.pending = next_observation, info, next_choice
        self.episode_metrics.add(reward, info, self.env)
        self.rollout.append((
            choice.index, choice.expected_return, choice.cvar, choice.fraction,
            choice.risk_state[7], choice.epsilon,
        ))
        updates = {}
        for agent, name in ((self.qr, "qrdqn"), (self.sac, "sac")):
            if (
                self.step >= agent.learning_starts
                and self.step % agent.train_freq.frequency == 0
                and agent.replay_buffer.size() >= agent.batch_size
            ):
                agent.train(gradient_steps=agent.gradient_steps, batch_size=agent.batch_size)
                updates[name] = dict(agent.logger.name_to_value)
                agent.logger.dump(self.step)
        return done, updates

    def rollout_metrics(self):
        values = np.asarray(self.rollout, dtype=np.float64)
        _, expected, cvar, fraction, exposure, epsilon = values.mean(axis=0)
        frequencies = np.bincount(values[:, 0].astype(np.int64), minlength=3) / len(values)
        self.rollout.clear()
        return {
            "expected_return": expected, "cvar": cvar, "position_size": fraction,
            "exposure": exposure, "epsilon": epsilon, "sell_frequency": frequencies[0],
            "hold_frequency": frequencies[1], "buy_frequency": frequencies[2],
        }

    def snapshot(self, run_id, identities):
        return {
            "format": 1,
            "global_step": self.step,
            "episodes_completed": self.episodes,
            "episode_index": self.episodes + int(not self.env.done),
            "observation": self.observation,
            "info": self.info,
            "pending": asdict(self.pending) if self.pending is not None else None,
            "env": {key: getattr(self.env, key) for key in ("t", "portfolio", "peak_equity", "done")},
            "env_rng": self.env.np_random.bit_generator.state,
            "env_seed": self.env.np_random_seed,
            "rng": rng_state(),
            "episode_metrics": asdict(self.episode_metrics),
            "rollout": self.rollout,
            "best": self.best,
            "last_validation": self.last_validation,
            "epsilon": self.qr.exploration_rate,
            "updates": {"qrdqn": self.qr._n_updates, "sac": self.sac._n_updates},
            "mlflow_run_id": run_id,
            "config": self.config,
            **identities,
        }

    def restore(self, state):
        self.step, self.episodes = state["global_step"], state["episodes_completed"]
        self.observation, self.info = state["observation"], state["info"]
        self.pending = Decision(**state["pending"]) if state["pending"] is not None else None
        for key, value in state["env"].items():
            setattr(self.env, key, value)
        self.env.np_random.bit_generator.state = state["env_rng"]
        self.env._np_random_seed = state["env_seed"]
        self.episode_metrics = FinancialMetrics(**state["episode_metrics"])
        self.rollout = state["rollout"]
        self.best, self.last_validation = state["best"], state["last_validation"]
        for agent, name in ((self.qr, "qrdqn"), (self.sac, "sac")):
            if agent.num_timesteps != self.step or agent._n_updates != state["updates"][name]:
                raise ValueError(f"Compteurs incohérents pour {name}.")
        if self.qr.exploration_rate != state["epsilon"]:
            raise ValueError("Epsilon incohérent dans le checkpoint.")
        restore_rng(state["rng"])


def _record_updates(updates, step):
    if "qrdqn" in updates:
        tracker.log_metrics("train/qrdqn", {"quantile_huber_loss": updates["qrdqn"]["train/loss"]}, step)
    if "sac" in updates:
        sac = updates["sac"]
        metrics = {"actor_loss": sac["train/actor_loss"], "critic_loss": sac["train/critic_loss"], "entropy_coefficient": sac["train/ent_coef"]}
        if "train/ent_coef_loss" in sac:
            metrics["entropy_coefficient_loss"] = sac["train/ent_coef_loss"]
        tracker.log_metrics("train/sac", metrics, step)


def train_joint(train, validation, train_cache, validation_cache, output, config, device, *, resume=False):
    train_cache.require_complete()
    validation_cache.require_complete()
    env = core.TradingEnv(train, **config["environment"])
    vae_path = output / "vae" / "best.pt"
    vae = load_frozen_vae(vae_path, device, train_cache=train_cache, validation_cache=validation_cache)
    with vae_path.open("rb") as file:
        vae_digest = hashlib.file_digest(file, "sha256").hexdigest()
    identities = {
        "vae_sha256": vae_digest,
        "train_cache": train_cache.identity,
        "validation_cache": validation_cache.identity,
        "device": str(device),
    }
    checkpoints = JointCheckpoints(output / "joint")
    options = config["joint"]
    validation_options = config["validation"]
    with writer_lock(checkpoints.directory), _stop_at_boundary() as stopping:
        state = None
        if resume:
            qr, sac, state = checkpoints.load("latest", RiskQRDQN, device, with_replay=True)
            if state["format"] != 1 or state["config"] != config or any(
                state[key] != value for key, value in identities.items()
            ):
                raise ValueError("La configuration, le VAE, l'appareil ou les caches ont changé.")
        else:
            if checkpoints.index.exists():
                raise FileExistsError("Une exécution existe déjà. Utiliser --resume ou un autre output.")
            qr, sac = _create_agents(env, config, device)
        loop = JointTrainer(env, train_cache, qr, sac, vae, config)
        run_id = state["mlflow_run_id"] if state is not None else None
        with tracker.run(output, "Joint QR-DQN + SAC Training", run_id=run_id) as run:
            if state is None:
                tracker.log_config(config)
            else:
                loop.restore(state)
            if loop.step == loop.total:
                return loop.step
            pending_updates = {}
            while loop.step < loop.total:
                complete_episode, updates = loop.advance()
                pending_updates.update(updates)
                final = loop.step == loop.total
                halt = stopping()
                log_now = loop.step % options["log_every"] == 0 or complete_episode or final or halt
                if log_now:
                    tracker.log_metrics("train/rollout", loop.rollout_metrics(), loop.step)
                    tracker.log_metrics("train/financial", loop.episode_metrics.values(), loop.step)
                    _record_updates(pending_updates, loop.step)
                    pending_updates.clear()
                    print(f"Joint {loop.step}/{loop.total}  equity={loop.info['equity']:.2f}", flush=True)
                improved = False
                if final or loop.step % validation_options["every"] == 0:
                    metrics, curve = evaluate(
                        qr, sac, vae, validation, validation_cache, config["environment"],
                        max_steps=validation_options["max_steps"], collect_curve=True,
                    )
                    tracker.log_metrics("validation", metrics, loop.step)
                    loop.last_validation = loop.step
                    score = metrics["cumulative_return"]
                    if score > loop.best:
                        loop.best = score
                        improved = True
                        save_curve(checkpoints.directory / "best_validation_equity.csv", curve)
                    print(f"Validation {loop.step}  rendement net={score:.6%}", flush=True)
                halt = halt or stopping()
                if improved or final or halt or loop.step == 1 or loop.step % options["checkpoint_every"] == 0:
                    tags = ["latest"]
                    if improved:
                        tags.append("best")
                    if final:
                        tags.append("final")
                    checkpoints.save(qr, sac, loop.snapshot(run.info.run_id, identities), tags=tags)
                    if improved:
                        best_path = checkpoints.find("best")
                        for name in ("qrdqn.zip", "sac.zip"):
                            tracker.log_artifact(best_path / name, "best")
                        for extension in ("csv", "png"):
                            tracker.log_artifact(
                                checkpoints.directory / f"best_validation_equity.{extension}", "best"
                            )
                if halt:
                    print(f"Interruption après le pas {loop.step}, checkpoint latest enregistré.", flush=True)
                    break
    return loop.step
