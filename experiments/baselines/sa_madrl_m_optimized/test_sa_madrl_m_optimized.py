"""Contracts for optimized mean-field features, Double-DQN and physical parity."""
from dataclasses import replace
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from experiments.baselines.sa_madrl_m_optimized.agent import Agent, InferenceAgent
from experiments.baselines.sa_madrl_m_optimized.environment import TrainingEngine
from experiments.baselines.sa_madrl_m_optimized.features import INPUT_DIM, SLICES, influence_mass
from experiments.baselines.sa_madrl_m_optimized.inference import InferenceEngine
from experiments.baselines.sa_madrl_m_optimized.learning import double_bootstrap, update
from experiments.baselines.sa_madrl_m_optimized.model import QNetwork
from experiments.baselines.sa_madrl_m_optimized.replay import Replay
from experiments.baselines.sa_madrl_m_optimized.rollout import collect
from experiments.baselines.sa_madrl_m_optimized.train import Config, main, source_hashes
from experiments.baselines.sa_madrl_m.environment import TrainingEngine as ReferenceEngine
from experiments.baselines.common.test_baselines import physical_state
from lo_reward import Ledger, RewardConfig


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_influence_mass_preserves_population_strength(self):
        self.assertEqual(float(influence_mass([])), 0.)
        self.assertGreater(float(influence_mass([2., 2.])), float(influence_mass([2.])))
        with self.assertRaises(ValueError):
            influence_mass([-1.])

    def test_candidate_set_q_is_permutation_equivariant_and_masked(self):
        torch.manual_seed(7)
        model = QNetwork(); x = torch.randn(3, 10, INPUT_DIM)
        mask = torch.tensor([[1] * 7 + [0] * 3, [1] * 10, [1] + [0] * 9], dtype=torch.bool)
        order = torch.randperm(10)
        torch.testing.assert_close(model(x[:, order], mask[:, order]), model(x, mask)[:, order])
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 109698)

    def test_double_q_uses_legal_online_choice_and_target_value(self):
        online = torch.tensor([[4., 1000., 3.], [20., 2., 1.]])
        target = torch.tensor([[7., 9999., 9.], [50., 8., 100.]])
        masks = torch.tensor([[True, False, True], [False, True, True]])
        torch.testing.assert_close(double_bootstrap(online, target, masks), torch.tensor([7., 8.]))

    def test_full_horizon_actions_physics_and_reward_match_reference(self):
        torch.manual_seed(42)
        agent = Agent(); mine = TrainingEngine(42, 200, RewardConfig())
        reference = ReferenceEngine(42, 200, RewardConfig())
        class Forced:
            def decide(self, observations, *args, **kwargs):
                return prepared.selected, [0.] * len(observations), [0.] * len(observations)
        forced = Forced(); decisions = 0
        for _ in range(200):
            prepared = mine.prepare(agent, greedy=True)
            other = reference.prepare(forced, greedy=True)
            self.assertEqual(prepared.actions, other.actions)
            for obs in prepared.observations:
                self.assertEqual(obs['mf_features'].shape, (10, INPUT_DIM))
                self.assertFalse(obs['mf_features'][:, SLICES['own']][:, -4:].any())
                decisions += 1
            done = mine.execute(prepared)
            self.assertEqual(done, reference.execute(other))
            self.assertEqual(physical_state(mine), physical_state(reference))
            self.assertEqual(mine.ledger.rows, reference.ledger.rows)
            if done:
                break
        self.assertEqual(mine.step, 200); self.assertGreater(decisions, 0)

    def test_replay_update_changes_online_not_frozen_target_gradients(self):
        torch.manual_seed(42)
        cfg = replace(Config(), max_steps=12, batch_size=16, microbatch=8,
                      warmup=16, gradient_steps=2)
        agent = Agent(epsilon_steps=100); row, trajectory, credits, _ = collect(agent, cfg, 1, details=True)
        replay = Replay(1000, 7); replay.extend(trajectory.rows)
        before = {name: value.detach().clone() for name, value in agent.online.named_parameters()}
        metrics = update(agent, replay, cfg)
        self.assertEqual(metrics['learner_steps'], 2)
        self.assertAlmostEqual(row['reward_reconcile_error'], 0.)
        self.assertTrue(any(not torch.equal(before[name], value)
                            for name, value in agent.online.named_parameters()))
        self.assertTrue(all(parameter.grad is None and not parameter.requires_grad
                            for parameter in agent.target.parameters()))
        self.assertEqual(agent.target_updates, 2); self.assertGreater(len(credits), 0)

    def test_exploration_anneals_and_inference_never_builds_reward(self):
        agent = Agent(epsilon_steps=10)
        self.assertEqual(agent.epsilon, 1.)
        agent.interaction_steps = 5; self.assertAlmostEqual(agent.epsilon, .525)
        agent.interaction_steps = 20; self.assertAlmostEqual(agent.epsilon, .05)
        policy = InferenceAgent(agent.online)
        with patch.object(Ledger, '__init__', side_effect=AssertionError('inference reward')):
            engine = InferenceEngine(43, 8)
        while True:
            with patch.object(agent.target, 'forward', side_effect=AssertionError('target forward')):
                done = engine.execute(engine.prepare(policy))
            if done:
                break
        self.assertEqual(engine.step, 8)

    def test_exact_resume_restores_replay_optimizer_targets_and_rng(self):
        args = ['--device', 'cpu', '--max-steps', '4', '--episodes-per-update', '1',
            '--batch-size', '4', '--microbatch', '2', '--warmup', '4',
            '--gradient-steps', '1', '--replay-capacity', '100', '--eval-count', '1',
            '--eval-every', '1', '--checkpoint-every', '1']
        results = Path(__file__).resolve().parent / 'results'; results.mkdir(exist_ok=True)
        with (tempfile.TemporaryDirectory(dir=results, prefix='resume_test_') as temporary,
              redirect_stdout(io.StringIO())):
            resumed, continuous = Path(temporary) / 'resumed', Path(temporary) / 'continuous'
            main(args + ['--episodes', '1', '--output-dir', str(resumed)])
            main(args + ['--episodes', '2', '--output-dir', str(resumed),
                         '--resume', str(resumed / 'checkpoints/latest_model.pt')])
            main(args + ['--episodes', '2', '--output-dir', str(continuous)])
            left, left_meta, left_replay = Agent.load(
                resumed / 'checkpoints/latest_model.pt', training=True)
            right, right_meta, right_replay = Agent.load(
                continuous / 'checkpoints/latest_model.pt', training=True)
            self.assertEqual(left_meta['source_sha256'], source_hashes())
            self.assertEqual(left.interaction_steps, right.interaction_steps)
            self.assertEqual(left.gradient_steps, right.gradient_steps)
            self.assertEqual(len(left_replay), len(right_replay))
            for a, b in ((left.online, right.online), (left.target, right.target)):
                for key, value in a.state_dict().items():
                    torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
            self.assertEqual([row['decision_id'] for row in left_replay.sample(4)],
                             [row['decision_id'] for row in right_replay.sample(4)])


if __name__ == '__main__':
    unittest.main()
