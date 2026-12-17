"""Paper-attention math, mask/Double targets, local credit and restart contracts."""
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from torch.nn import functional as F
from experiments.baselines.gat_d3qn import bootstrap
from experiments.baselines.gat_d3qn.agent import Agent
from experiments.baselines.gat_d3qn.environment import TrainingEngine
from experiments.baselines.gat_d3qn.inference import InferenceAgent, InferenceEngine
from experiments.baselines.gat_d3qn.model import Attention, NODE_COUNT, DIRECTED_RELATIONS
from experiments.baselines.gat_d3qn.learning import double_bootstrap, update
from experiments.baselines.gat_d3qn.replay import Episode, Replay, batch
from experiments.baselines.gat_d3qn.rollout import collect
from experiments.baselines.gat_d3qn.train import Config, main, validate, source_hashes
from experiments.baselines.common.test_baselines import physical_state
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics
from lo_env import Engine
from lo_reward import Ledger, RewardConfig


def zero_counts(state):
    result = state.copy()
    start = 1
    for count, width in ((10, 18), (5, 10), (300, 13)):
        end = start + count * width
        result[start:end].reshape(count, width)[:, -4:] = 0
        start = end
    return result


class ReferenceAdapter:
    def __init__(self, agent):
        self.agent = agent
        self.observations = []

    def decide(self, observations, *args, **kwargs):
        self.observations = [dict(obs, low_self_state=zero_counts(obs['low_self_state'])) for obs in observations]
        return self.agent.decide(self.observations, *args, **kwargs)


class GATD3QNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sparse_paper_attention_matches_dense_and_is_permutation_equivariant(self):
        torch.manual_seed(7)
        layer = Attention(4)
        nodes = torch.randn(3, 4)
        adjacency = torch.tensor([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=torch.bool)
        target, source = adjacency.nonzero(as_tuple=True)
        sparse = layer(nodes, target, source)
        transformed = layer.transform(nodes)
        pair = torch.cat((transformed[:, None, :].expand(3, 3, 4),
                          transformed[None, :, :].expand(3, 3, 4)), -1)
        scores = torch.sigmoid(F.leaky_relu(pair @ layer.attention, .2)).masked_fill(~adjacency, -torch.inf)
        expected = scores.softmax(-1) @ transformed.relu()
        torch.testing.assert_close(sparse, expected)
        perm = torch.tensor([2, 0, 1])
        t, s = adjacency[perm][:, perm].nonzero(as_tuple=True)
        torch.testing.assert_close(layer(nodes[perm], t, s), sparse[perm])
        sparse.square().sum().backward()
        self.assertGreater(layer.attention.grad.abs().sum().item(), 0.)

    def test_double_q_selects_legal_online_action_then_evaluates_target(self):
        online = torch.tensor([[4., 1000., 3.], [20., 2., 1.]])
        target = torch.tensor([[7., 9999., 9.], [50., 8., 100.]])
        masks = torch.tensor([[True, False, True], [False, True, True]])
        torch.testing.assert_close(double_bootstrap(online, target, masks), torch.tensor([7., 8.]))
        with self.assertRaises(ValueError):
            double_bootstrap(online[:1], target[:1], torch.zeros(1, 3, dtype=torch.bool))

    def test_delayed_credit_actual_duration_and_serve_boundaries(self):
        trajectory = Episode()
        marker = object()
        trajectory.rows = [dict(observation=marker, decision_id=decision, mcs_id=0,
            serve_id=serve, step=step) for decision, serve, step in [(10, 1, 0), (11, 1, 2), (12, 2, 5)]]
        trajectory.finish(0, [dict(decision_id=10, step=3, reward=2.),
            dict(decision_id=11, step=4, reward=-1.), dict(decision_id=12, step=6, reward=.5)],
            {1: 5, 2: 7}, 7, replace(Config(), gamma=.9))
        a, b, c = trajectory.rows
        self.assertAlmostEqual(a['reward'], 2 * .9 ** 3)
        self.assertAlmostEqual(a['discount'], .9 ** 2)
        self.assertFalse(a['terminal']); self.assertIs(a['next_observation'], marker)
        self.assertTrue(b['terminal']); self.assertIsNone(b['next_observation'])
        self.assertEqual(b['duration'], 3)
        self.assertTrue(c['terminal'])
        self.assertAlmostEqual(sum(r['undiscounted_reward'] for r in trajectory.rows), 1.5)

    def test_full_horizon_matches_current_physics_reward_and_masked_raw_input(self):
        torch.manual_seed(42)
        agent = Agent()
        mine = TrainingEngine(42, 200, RewardConfig())
        reference = Engine(42, 200, RewardConfig())
        adapter = ReferenceAdapter(agent)
        decisions = 0
        for _ in range(200):
            a = mine.prepare(agent, greedy=True)
            b = reference.prepare(adapter, greedy=True)
            self.assertEqual(a.actions, b.actions)
            for obs, ref in zip(a.observations, adapter.observations):
                np.testing.assert_array_equal(obs['low_self_state'], ref['low_self_state'])
                np.testing.assert_array_equal(obs['low_candidates'], ref['low_candidates'])
                np.testing.assert_array_equal(obs['low_candidate_mask'], ref['low_candidate_mask'])
                decisions += 1
            done = mine.execute(a)
            self.assertEqual(done, reference.execute(b))
            self.assertEqual(physical_state(mine), physical_state(reference))
            self.assertEqual(mine.ledger.rows, reference.ledger.rows)
            if done:
                break
        self.assertEqual(mine.step, 200)
        print(f'GAT_D3QN_PARITY seed42 steps200 decisions={decisions}; physics/reward/candidates/noprior identical', flush=True)

    def test_raw_replay_bounded_storage_and_td_updates_gat(self):
        torch.manual_seed(42)
        agent = Agent()
        cfg = replace(Config(), max_steps=10, batch_size=8, microbatch=2, warmup=8, gradient_steps=2)
        row, trajectory, _, _ = collect(agent, cfg, 1)
        self.assertLess(len({id(r['observation'].graph) for r in trajectory.rows}), len(trajectory))
        replay = Replay(100, 17); replay.extend(trajectory.rows)
        restored = pickle.loads(pickle.dumps(replay))
        self.assertEqual([r['decision_id'] for r in replay.sample(8)], [r['decision_id'] for r in restored.sample(8)])
        small = Replay(3); small.extend(trajectory.rows)
        self.assertEqual(len(small), 3)
        before = {n: p.detach().clone() for n, p in agent.online.named_parameters()}
        metrics = update(agent, replay, cfg)
        self.assertEqual(metrics['learner_steps'], 2)
        self.assertEqual(metrics['auxiliary_loss'], 0.)
        self.assertAlmostEqual(row['reward_reconcile_error'], 0.)
        for prefix in ('encoder.layers.0', 'encoder.layers.1', 'value', 'advantage'):
            self.assertTrue(any(not torch.equal(before[n], p) for n, p in agent.online.named_parameters() if n.startswith(prefix)), prefix)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in agent.target.parameters()))
        self.assertFalse(any('embedding' in r for r in replay.rows))

    def test_unsigned_edges_shared_graph_inference_and_exploration(self):
        torch.manual_seed(41)
        agent = Agent(); engine = TrainingEngine(43, 8, RewardConfig())
        prepared = engine.prepare(agent, greedy=True)
        trajectory = Episode(); trajectory.add(prepared, engine.step, 1)
        observations = batch([r['observation'] for r in trajectory.rows], 'cpu')
        with torch.no_grad():
            scores = agent.online(*observations)
            actions, values = agent.choose(prepared.observations, prepared.context[0])
        greedy = scores.masked_fill(~observations[2], -torch.inf).argmax(-1)
        self.assertEqual(actions, greedy.tolist())
        for i, choice in enumerate(actions):
            self.assertAlmostEqual(values[i], scores[i, choice].item(), places=5)
        changed_signs = {name: ('negative' if sign == 'positive' else 'positive', target, source)
                         for name, (sign, target, source) in DIRECTED_RELATIONS.items()}
        with patch.dict(DIRECTED_RELATIONS, changed_signs), torch.no_grad():
            torch.testing.assert_close(agent.online(*observations), scores, rtol=0, atol=0)
        target, source = agent.online.encoder.unsigned_edges(observations[0][:1, 1 + agent.online.encoder.snapshot_layout.node_feature_dim:])
        pairs = torch.stack((target, source), 1)
        self.assertEqual(len(pairs), len(torch.unique(pairs, dim=0)))
        self.assertTrue(torch.isin(torch.arange(NODE_COUNT), target[target == source]).all())
        uniforms = np.linspace(.01, .99, len(prepared.observations))
        a, _ = agent.choose(prepared.observations, prepared.context[0], uniforms, greedy=False)
        b, _ = agent.choose(prepared.observations, prepared.context[0], uniforms, greedy=False)
        self.assertEqual(a, b)
        self.assertTrue(all(obs['low_candidate_mask'][choice] for obs, choice in zip(prepared.observations, a)))

    def test_full_horizon_q_only_inference_has_no_reward_or_target_forward(self):
        torch.manual_seed(42)
        agent = Agent(); policy = InferenceAgent(agent.online, 'cpu')
        with patch.object(Ledger, '__init__', side_effect=AssertionError('Inference reward initialized')):
            inference = InferenceEngine(43, 200)
        training = TrainingEngine(43, 200, RewardConfig())
        movement = MovementCost()
        for _ in range(200):
            with patch.object(agent.target, 'forward', side_effect=AssertionError('Inference target forward')):
                a = inference.prepare(policy)
                done = inference.execute(a); movement.observe(inference.world)
            b = training.prepare(agent, greedy=True)
            self.assertEqual(a.actions, [{k: v for k, v in x.items()
                if k not in ('low_decision_id', 'low_candidate_priority_reward')} for x in b.actions])
            self.assertEqual(done, training.execute(b))
            self.assertEqual(physical_state(inference), physical_state(training))
            if done:
                break
        self.assertEqual(inference.step, 200)
        self.assertFalse(hasattr(inference, 'ledger'))
        metrics = business_metrics(inference.world, movement)
        self.assertAlmostEqual(metrics['total_ev_charging_net_profit'], metrics['mcs_ev_charging_profit']
                               + metrics['fcs_ev_charging_profit'] - metrics['mcs_nonservice_movement_cost'])

    def test_save_resume_replays_target_optimizer_and_rng_exactly(self):
        args = ['--device', 'cpu', '--max-steps', '4', '--episodes-per-update', '1',
            '--batch-size', '4', '--microbatch', '1', '--warmup', '4', '--gradient-steps', '1',
            '--replay-capacity', '100', '--eval-count', '1', '--eval-every', '1', '--checkpoint-every', '1']
        results = bootstrap.HERE / 'results'; results.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=results, prefix='restart_test_') as tmp, redirect_stdout(io.StringIO()):
            resumed, full = Path(tmp) / 'resumed', Path(tmp) / 'continuous'
            main(args + ['--episodes', '1', '--output-dir', str(resumed)])
            main(args + ['--episodes', '2', '--output-dir', str(resumed), '--resume', str(resumed / 'checkpoints/latest_model.pt')])
            main(args + ['--episodes', '2', '--output-dir', str(full)])
            a, _, ra = Agent.load(resumed / 'checkpoints/latest_model.pt', training=True)
            b, _, rb = Agent.load(full / 'checkpoints/latest_model.pt', training=True)
            self.assertEqual(a.environment_steps, b.environment_steps)
            self.assertEqual(a.gradient_steps, b.gradient_steps)
            self.assertEqual(len(ra), len(rb))
            for left, right in ((a.online, b.online), (a.target, b.target)):
                for key, value in left.state_dict().items():
                    torch.testing.assert_close(value, right.state_dict()[key], rtol=0, atol=0)
            self.assertEqual([r['decision_id'] for r in ra.sample(4)], [r['decision_id'] for r in rb.sample(4)])
            inferred, meta = InferenceAgent.load(resumed / 'checkpoints/latest_model.pt', 'cpu')
            self.assertEqual(meta['source_sha256'], source_hashes())
            self.assertFalse(hasattr(inferred, 'target'))
            self.assertTrue((resumed / 'convergence_curves.png').exists())

    def test_configuration_blocks_data_leakage_and_bad_replay(self):
        for cfg in (replace(Config(), seed=4100, episodes=1), replace(Config(), replay_capacity=10),
                    replace(Config(), target_tau=0), replace(Config(), epsilon_steps=0)):
            with self.assertRaises(ValueError):
                validate(cfg)
        self.assertEqual(asdict(Config())['reward'], asdict(RewardConfig()))


if __name__ == '__main__':
    unittest.main()
