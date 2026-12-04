"""Small integration tests without downloading model weights or using market data."""

import copy
import signal
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from . import all as core
from .backtest import backtest
from .checkpoint_manager import JointCheckpoints
from .kronos_cache import KronosCache
from .train_joint import JointTrainer, RiskQRDQN, _create_agents, train_joint
from .train_vae import load_frozen_vae, train_vae


class StubKronos:
    device = "cpu"

    def encode(self, market, timestamps):
        row = torch.arange(core.LATENT_DIM, dtype=torch.float32) / core.LATENT_DIM
        features = torch.cat((market, market[:, 4:5] * market[:, :4].mean(dim=1, keepdim=True)), dim=1)
        scenarios = features[-core.PRED_LEN :].expand(core.N_SCENARIOS, -1, -1)
        return row + market[-1, 3] / 100.0, scenarios


def fixture(path):
    rows_per_split = core.WINDOW + 3
    rows = rows_per_split * 3
    close = np.linspace(98, 105, rows, dtype=np.float32)
    market = np.column_stack((close, close + 0.1, close - 0.1, close, np.linspace(10, 20, rows))).astype(np.float32)
    timestamps = pd.Series(pd.date_range("2025-01-01", periods=rows, freq="min", tz="UTC"))
    datasets, caches = {}, {}
    for split, name in enumerate(("train", "validation", "test")):
        start = split * rows_per_split
        dataset = core.DatasetKronos(market, timestamps, close, close, start, start + rows_per_split)
        cache_path = path / "cache" / name
        cache = KronosCache(cache_path, dataset, seed=42, chunk_size=3)
        cache.extract(StubKronos(), limit=1)
        cache = KronosCache(cache_path, dataset, seed=42, chunk_size=3)
        assert cache.completed == 1
        cache.extract(StubKronos())
        assert cache.complete
        datasets[name], caches[name] = dataset, cache
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["vae"].update(epochs=1, batch_size=2)
    config["joint"].update(total_timesteps=5, log_every=2, checkpoint_every=2)
    config["validation"]["every"] = 3
    for agent in ("qrdqn", "sac"):
        config[agent].update(buffer_size=16, batch_size=2, learning_starts=2, train_freq=1)
    config["qrdqn"]["target_update_interval"] = 2
    return datasets, caches, config


@contextmanager
def training_fixture():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        path = Path(directory)
        datasets, caches, config = fixture(path)
        try:
            yield path, datasets, caches, config
        finally:
            for cache in caches.values():
                cache.close()


class JointIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_bellman_greedy_uses_cvar_and_masks_terminal(self):
        quantiles = torch.tensor([2.0, 0.0, 0.5]).repeat(2, 32, 1)
        quantiles[:, 0, 0] = -20.0
        self.assertTrue((quantiles.mean(dim=1).argmax(dim=1) == 0).all())
        algorithm = SimpleNamespace(
            quantile_net_target=lambda obs: quantiles,
            n_quantiles=32,
            alpha=0.05,
            risk_aversion=0.30,
            gamma=0.9,
        )
        replay = SimpleNamespace(
            next_observations=None, rewards=torch.tensor([[1.0], [2.0]]),
            dones=torch.tensor([[0.0], [1.0]]), discounts=None,
        )
        expected = torch.tensor([[1.45], [2.0]]).expand(2, 32)
        torch.testing.assert_close(RiskQRDQN.bellman_targets(algorithm, replay), expected)

    def test_three_phases_and_shared_transitions(self):
        with training_fixture() as (path, datasets, caches, config):
            train_vae(caches["train"], caches["validation"], path, config, "cpu")
            train_vae(caches["train"], caches["validation"], path, config, "cpu", resume=True)
            samples = (datasets["train"], datasets["validation"], caches["train"], caches["validation"])
            advance = JointTrainer.advance

            def interrupt_after_second_step(loop):
                result = advance(loop)
                if loop.step == 2:
                    signal.raise_signal(signal.SIGINT)
                return result

            with patch.object(JointTrainer, "advance", interrupt_after_second_step):
                self.assertEqual(train_joint(*samples, path, config, "cpu"), 2)
            store = JointCheckpoints(path / "joint")
            interruption = torch.load(
                store.find("latest") / "state.pt", map_location="cpu", weights_only=False
            )
            self.assertIsNotNone(interruption["pending"])
            self.assertEqual(train_joint(*samples, path, config, "cpu", resume=True), 5)
            qr, sac, state = store.load("final", RiskQRDQN, "cpu", with_replay=True)
            self.assertEqual(state["mlflow_run_id"], interruption["mlflow_run_id"])
            self.assertGreater(qr._n_updates, 0)
            self.assertGreater(sac._n_updates, 0)
            self.assertEqual(state["global_step"], 5)
            q, s = qr.replay_buffer, sac.replay_buffer
            np.testing.assert_array_equal(q.rewards[:5], s.rewards[:5])
            np.testing.assert_array_equal(q.truncated[:5], s.truncated[:5])
            self.assertTrue(q.truncated[2, 0])
            np.testing.assert_array_equal(s.next_observations[0], s.observations[1])
            np.testing.assert_array_equal(s.next_observations[3], s.observations[4])
            np.testing.assert_array_equal(s.observations[:5, 0, 0], np.asarray(core.ACTIONS)[q.actions[:5, 0, 0]])
            sizes = sac.policy.unscale_action(s.actions[:5])
            self.assertTrue(((0 <= sizes) & (sizes <= 1)).all())
            self.assertTrue((path / "joint" / "best_validation_equity.csv").is_file())
            self.assertTrue((path / "joint" / "best_validation_equity.png").is_file())
            backtest(datasets["test"], caches["test"], path, "cpu")
            self.assertTrue((path / "backtest" / "equity.csv").is_file())

    def test_mid_episode_resume(self):
        with training_fixture() as (path, datasets, caches, config):
            train_vae(caches["train"], caches["validation"], path, config, "cpu")
            vae = load_frozen_vae(path / "vae" / "best.pt", "cpu")
            train = datasets["train"]
            first_env = core.TradingEnv(train, **config["environment"])
            qr, sac = _create_agents(first_env, config, "cpu")
            initial = copy.deepcopy(qr.policy.state_dict())
            loop = JointTrainer(first_env, caches["train"], qr, sac, vae, config)
            with patch("kronos_architect.wrappers.np.random.randint", return_value=2):
                loop.advance()
            self.assertEqual(len(first_env.portfolio["positions"]), 1)
            store = JointCheckpoints(path / "joint")
            store.directory.mkdir()
            store.save(qr, sac, loop.snapshot("test-run", {}), tags=("latest",))

            def advance_with_both_samples(trainer):
                buffer = trainer.qr.replay_buffer
                with patch.object(buffer, "sample", side_effect=lambda batch_size, env: buffer._get_samples(
                    np.array([0, 1]), env=env
                )):
                    trainer.advance()

            advance_with_both_samples(loop)
            expected = loop.snapshot("test-run", {})
            restored_qr, restored_sac, state = store.load("latest", RiskQRDQN, "cpu", with_replay=True)
            resumed = JointTrainer(
                core.TradingEnv(train, **config["environment"]),
                caches["train"], restored_qr, restored_sac, vae, config,
            )
            resumed.restore(state)
            advance_with_both_samples(resumed)
            self.assertEqual(resumed.info, expected["info"])
            self.assertEqual(resumed.pending.index, expected["pending"]["index"])
            self.assertEqual(resumed.pending.fraction, expected["pending"]["fraction"])
            for key, result in loop.qr.policy.state_dict().items():
                torch.testing.assert_close(restored_qr.policy.state_dict()[key], result, rtol=0, atol=0)
            for key, result in loop.sac.policy.state_dict().items():
                torch.testing.assert_close(restored_sac.policy.state_dict()[key], result, rtol=0, atol=0)
            for encoder in ("deepsets", "scenario_encoder"):
                self.assertTrue(any(
                    encoder in name and "quantile_net_target" not in name and not torch.equal(value, initial[name])
                    for name, value in qr.policy.state_dict().items()
                ))
