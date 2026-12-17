"""Feature contracts, full physical/reward parity, PPO and restart verification."""
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict, replace
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from experiments.baselines.handcrafted import bootstrap
from experiments.baselines.handcrafted.features import (
    SCHEMA, SELF_DIM, SELF_FIELDS, mcs_features, candidate_features)
from experiments.baselines.handcrafted.model import Agent, Actor, Critic
from experiments.baselines.handcrafted.environment import TrainingEngine
from experiments.baselines.handcrafted.inference import InferenceAgent, InferenceEngine
from experiments.baselines.handcrafted.observation import HandcraftedObservationBuilder
from experiments.baselines.handcrafted.rollout import Buffer, collect
from experiments.baselines.handcrafted.train import Config, main, source_hashes
from experiments.baselines.nodeonly.model import Actor as NodeActor, Critic as NodeCritic
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.common.test_baselines import physical_state
from config import MAX_CHARGE_PER_SESSION_KWH
from lo_env import Engine
from lo_reward import Ledger, RewardConfig
from node_features_v15 import OptimizedGraphSnapshotBuilder
from observation import ObservationBuilder
from observation_v15 import GlobalSignedGraphSnapshotBuilder
from po_ppo import update


def no_graphs():
    stack = ExitStack()
    for cls, method in ((OptimizedGraphSnapshotBuilder, 'build'),
                        (GlobalSignedGraphSnapshotBuilder, '_relations'),
                        (GlobalSignedGraphSnapshotBuilder, '_edge_bits')):
        stack.enter_context(patch.object(cls, method, side_effect=AssertionError('Handcrafted built a graph')))
    return stack


class ReferenceAdapter:
    def __init__(self, agent, engine):
        self.agent, self.engine = agent, engine
        self.builder = HandcraftedObservationBuilder(engine.world)

    def decide(self, observations, *args, **kwargs):
        self.builder.set_decision_context(self.engine.phases)
        converted = []
        for original in observations:
            mcs = self.engine.world.MCSs[int(original['low_self_state'][0])]
            manual = self.builder.obs_mcs(mcs)
            for name in ('candidate_ids', 'low_candidate_mask', 'high_action_mask'):
                np.testing.assert_array_equal(manual[name], original[name])
            np.testing.assert_array_equal(manual['low_candidates'][:, 6:], original['low_candidates'][:, 7:10])
            legacy = ObservationBuilder().obs_mcs(mcs, self.engine.world.FCSs)
            np.testing.assert_array_equal(manual['low_candidates'][:, :6], legacy['low_candidates'])
            np.testing.assert_array_equal(manual['low_self_state'][:2], legacy['low_self_state'][:2])
            converted.append(manual)
        return self.agent.decide(converted, *args, **kwargs)


class HandcraftedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_formula_weights_deduplication_and_no_count_column(self):
        point = [121., 31.]
        mcs = NS(id=0, pos=point, remain=150., consecutive_voluntary_wait_steps=5)
        idle = NS(id=1, pos=point, remain=MAX_CHARGE_PER_SESSION_KWH / 2,
                  is_broken=False, is_energy_stranded=False)
        busy_mcs = NS(id=2, pos=point, remain=MAX_CHARGE_PER_SESSION_KWH,
                      is_broken=False, is_energy_stranded=False)
        iev = NS(id=20, pos=point, is_iev=True, is_quasi=False, wait_time_steps=2)
        free = NS(id=1, pos=point, available_slots=2)
        busy_fcs = NS(id=2, pos=point, available_slots=0)
        ev = NS(id=10, pos=point, remain=20., is_iev=False, is_quasi=True,
                near_quasi=[], near_iev=[iev, iev], near_idle_mcs=[mcs, idle, idle],
                near_task_mcs=[idle, busy_mcs], near_available_fcs=[free, free], near_busy_fcs=[busy_fcs])
        mcs.near_quasi, mcs.near_idle_mcs, mcs.near_available_fcs = [ev], [idle], [free]
        expected = [.75, 0., 2.625 / 5.625, 1.875 / 3.875, .875 / 1.875, 2.1 / 4.1]
        np.testing.assert_allclose(candidate_features(mcs, ev), expected, rtol=1e-6)
        np.testing.assert_allclose(mcs_features(mcs, (6, 2)),
            [.5, .75 / (3.75 + 1e-8), .5, .5, 2 / 3], rtol=1e-6)
        before = candidate_features(mcs, ev)
        ev.need_power = 1e9
        np.testing.assert_array_equal(candidate_features(mcs, ev), before)
        self.assertEqual(SELF_DIM, 5)
        self.assertFalse(SCHEMA['candidate_count_feature'])
        self.assertFalse(any('count' in field for field in SELF_FIELDS))

    def test_full_horizon_features_actions_physics_reward_match_current_engine(self):
        torch.manual_seed(42)
        agent = Agent()
        with no_graphs():
            mine = TrainingEngine(42, 200, RewardConfig())
        reference = Engine(42, 200, RewardConfig())
        adapter = ReferenceAdapter(agent, reference)
        self.assertEqual(initial_world_hash(mine.world), initial_world_hash(reference.world))
        checks = 0
        for _ in range(200):
            with no_graphs():
                a = mine.prepare(agent)
            b = reference.prepare(adapter)
            self.assertEqual(a.actions, b.actions)
            np.testing.assert_array_equal(a.global_state, b.global_state)
            np.testing.assert_array_equal(a.context, b.context)
            for manual in a.observations:
                self.assertEqual(manual['low_self_state'].shape, (5,))
                self.assertEqual(manual['low_candidates'].shape, (10, 9))
                self.assertFalse(manual['low_candidates'][~manual['low_candidate_mask'], :6].any())
                checks += 1
            with no_graphs():
                done = mine.execute(a)
            self.assertEqual(done, reference.execute(b))
            self.assertEqual(physical_state(mine), physical_state(reference))
            self.assertEqual(mine.ledger.rows, reference.ledger.rows)
            self.assertEqual(mine.business_events, reference.business_events)
            self.assertEqual(mine.current, reference.current)
            if done:
                break
        self.assertEqual(mine.step, 200)
        self.assertGreater(checks, 0)
        print(f'HANDCRAFTED_PARITY seed42 steps200 decisions={checks}; features/candidates/physics/reward identical', flush=True)

    def test_current_heads_context_boundary_and_padding(self):
        torch.manual_seed(12)
        agent = Agent()
        self.assertIs(Actor.forward, NodeActor.forward)
        self.assertIs(Critic.forward, NodeCritic.forward)
        reference_actor, reference_critic = NodeActor(), NodeCritic()
        for own, reference in ((agent.actor, reference_actor), (agent.critic, reference_critic)):
            shape = lambda module: {n: tuple(p.shape) for n, p in module.named_parameters()
                                    if not n.startswith('node_encoder.')}
            self.assertEqual(shape(own), shape(reference))
        with no_graphs():
            _, buffer, _, _ = collect(agent, replace(Config(), max_steps=8), 1)
        b = buffer.batch(range(min(8, len(buffer))), 'cpu')
        logits, auxiliary = agent.actor(b['states'], b['candidates'], b['context'])
        self.assertIsNone(auxiliary)
        changed = b['context'].clone(); changed[:, 1:] += 100
        torch.testing.assert_close(agent.actor(b['states'], b['candidates'], changed)[0], logits, rtol=0, atol=0)
        self.assertTrue((agent.distribution(logits, b['mask']).probs[~b['mask']] == 0).all())
        self.assertFalse(set(map(id, agent.actor.parameters())) & set(map(id, agent.critic.parameters())))
        self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in agent.actor.modules()))
        with self.assertRaises(ValueError):
            agent.actor(torch.zeros(len(b['states']), 6), b['candidates'], b['context'])
        # Stay follows the current independent branch, not a legacy candidate scorer.
        changed_candidates = b['candidates'].clone(); changed_candidates[:, 0, :6] += 10
        torch.testing.assert_close(agent.actor(b['states'], changed_candidates, b['context'])[0][:, 0],
                                   logits[:, 0], rtol=0, atol=0)

    def test_storage_preserves_each_mcs_and_ppo_has_no_auxiliary(self):
        torch.manual_seed(42)
        agent = Agent()
        cfg = replace(Config(), max_steps=24, epochs=1, minibatch=64, microbatch=16)
        with no_graphs():
            engine = TrainingEngine(43, 24, cfg.reward)
            prepared = engine.prepare(agent)
        buffer = Buffer(); buffer.add(prepared, engine.step, 1)
        self.assertGreater(len(buffer), 1)
        for row, observation in zip(buffer.rows, prepared.observations):
            np.testing.assert_array_equal(row['states'], observation['low_self_state'])
        saved = buffer.rows[0]['states'].copy()
        prepared.observations[0]['low_self_state'][:] = -99
        np.testing.assert_array_equal(buffer.rows[0]['states'], saved)
        with no_graphs():
            row, buffer, credits, _ = collect(agent, cfg, 1)
            before = {n: p.detach().clone() for n, p in agent.actor.named_parameters()}
            metrics = update(agent, buffer, cfg, 1)
        self.assertLess(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        for prefix in ('node_encoder.mcs_encoder', 'node_encoder.ev_encoder'):
            self.assertTrue(any(not torch.equal(before[n], p) for n, p in agent.actor.named_parameters() if n.startswith(prefix)))
        self.assertAlmostEqual(row['reward_reconcile_error'], 0.)
        self.assertAlmostEqual(row['margin_reconcile_error'], 0.)
        self.assertAlmostEqual(sum(e['reward'] for e in credits), sum(r['undiscounted_reward'] for r in buffer.rows))
        self.assertEqual(metrics['auxiliary_loss'], 0.)
        self.assertEqual(metrics['auxiliary_observed'], 0)
        self.assertFalse(any('target' in key and key not in ('return_target',) for key in buffer.rows[0]))
        self.assertTrue(all(torch.isfinite(p).all() for p in list(agent.actor.parameters()) + list(agent.critic.parameters())))

    def test_actor_only_full_horizon_matches_training_without_reward_or_critic(self):
        torch.manual_seed(42)
        agent = Agent(); inference_agent = InferenceAgent(agent.actor, 'cpu')
        with no_graphs(), patch.object(Ledger, '__init__', side_effect=AssertionError('Inference initialized reward')):
            inference = InferenceEngine(43, 200)
        training = TrainingEngine(43, 200, RewardConfig())
        movement = MovementCost()
        for _ in range(200):
            with no_graphs(), patch.object(Ledger, '__init__', side_effect=AssertionError('Inference initialized reward')), \
                 patch.object(agent.critic, 'forward', side_effect=AssertionError('Inference used Critic')):
                a = inference.prepare(inference_agent)
                done = inference.execute(a)
                movement.observe(inference.world)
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
        self.assertGreaterEqual(metrics['mcs_cost'] + 1e-7, metrics['mcs_nonservice_movement_cost'])

    def test_save_resume_and_actor_only_loading(self):
        args = ['--device', 'cpu', '--max-steps', '5', '--episodes-per-update', '1',
                '--epochs', '1', '--minibatch', '16', '--microbatch', '8',
                '--eval-count', '1', '--eval-every', '1', '--checkpoint-every', '1']
        results = bootstrap.HERE / 'results'; results.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=results, prefix='test_restart_') as tmp, redirect_stdout(io.StringIO()):
            resumed, continuous = Path(tmp) / 'resumed', Path(tmp) / 'continuous'
            main(args + ['--episodes', '1', '--output-dir', str(resumed)])
            main(args + ['--episodes', '2', '--output-dir', str(resumed), '--resume', str(resumed / 'checkpoints/latest_model.pt')])
            main(args + ['--episodes', '2', '--output-dir', str(continuous)])
            a = torch.load(resumed / 'checkpoints/latest_model.pt', weights_only=False)
            b = torch.load(continuous / 'checkpoints/latest_model.pt', weights_only=False)
            for group in ('actor', 'critic'):
                for key in a[group]:
                    torch.testing.assert_close(a[group][key], b[group][key], rtol=0, atol=0)
            agent, meta = Agent.load(resumed / 'checkpoints/latest_model.pt', optimizers=True)
            inference, _ = InferenceAgent.load(resumed / 'checkpoints/latest_model.pt', 'cpu')
            self.assertEqual(meta['episode'], 2)
            self.assertEqual(meta['source_sha256'], source_hashes())
            self.assertTrue(agent.actor_optimizer.state)
            for key in a['actor']:
                torch.testing.assert_close(inference.actor.state_dict()[key], a['actor'][key], rtol=0, atol=0)
            self.assertTrue((resumed / 'convergence_curves.png').exists())
            with self.assertRaises(ValueError):
                main(args + ['--episodes', '1', '--output-dir', str(resumed)])

    def test_training_rejects_test_leakage_and_auxiliary(self):
        with self.assertRaises(ValueError):
            main(['--device', 'cpu', '--seed', '4100', '--episodes', '1'])
        with self.assertRaises(ValueError):
            main(['--device', 'cpu', '--success-coef', '.1'])
        self.assertEqual(asdict(Config())['reward'], asdict(RewardConfig()))


if __name__ == '__main__':
    unittest.main()
