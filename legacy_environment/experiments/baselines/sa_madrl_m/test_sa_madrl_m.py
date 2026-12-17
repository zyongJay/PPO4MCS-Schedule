"""Raw-node parity, three population kernels, lifecycle, delayed TD and resume."""
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np
import torch
from . import bootstrap
from .features import (candidate_features, weighted_mean, Intentions, Snapshot, SLICES,
                       INPUT_DIM, MCS_DIM, EV_DIM, FCS_DIM, SCHEMA, distance, available)
from .agent import Agent, InferenceAgent
from .environment import TrainingEngine
from .inference import InferenceEngine
from .model import QNetwork
from .learning import Episode, Observation, learn_episode
from .rollout import collect
from .train import Config, main, validate, source_hashes
from experiments.baselines.common.test_baselines import physical_state
from lo_env import Engine as ReferenceEngine
from lo_reward import RewardConfig, Ledger
from node_features_v15 import OptimizedGraphSnapshotBuilder


def mcs(key, point, remain):
    return NS(id=key, pos=list(point), remain=remain, is_idle=True, is_recharging=False,
              is_broken=False, is_energy_stranded=False, is_task=False)


def ev(key, point, need, following):
    return NS(id=key, pos=list(point), need_power=need, is_quasi=True,
              track=[list(point), list(following)], track_index=0)


def euclid(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        own, a, b = mcs(1, (0, 0), 100), mcs(2, (1, 0), 40), mcs(3, (0, 1), 20)
        x, y, impossible = ev(10, (1, 1), 10, (2, 2)), ev(11, (2, 0), 20, (2, 1)), ev(12, (1, 0), 200, (2, 0))
        fs = [NS(id=i, pos=list(p)) for i, p in [(1, (1, 0)), (2, (0, 2)), (3, (10, 0))]]
        world = NS(MCSs=[own, a, b], EVs=[x, y, impossible], FCSs=fs)
        mr, fr, er = np.zeros((3, 18), np.float32), np.zeros((3, 10), np.float32), np.zeros((3, 13), np.float32)
        mr[:, 0] = [1, 2, 4]; er[:, 0] = [3, 7, 999]; fr[:, 0] = [.2, .8, 999]
        fr[0, 2:6] = [0, .4, .5, .8]  # A full station still has informative release times.
        obs = dict(candidate_ids=np.array([-2, 10] + [-1] * 8),
            low_candidate_mask=np.array([True, True] + [False] * 8), low_candidates=np.zeros((10, 10), np.float32))
        obs['low_candidates'][0, 7] = 1
        return world, own, obs, (mr, fr, er), {2: (2, 0), 3: (0, 2)}

    def test_three_weighted_means_match_hand_calculation_including_busy_fcs(self):
        w, own, obs, raw, intentions = self.fixture()
        with patch('experiments.baselines.sa_madrl_m.features.distance', euclid):
            f, targets = candidate_features(w, own, obs, raw, intentions, .001, .75)
        um = np.array([39.7 / 2, 19.7 / 2])
        ue = np.array([10 / np.sqrt(8), 20 / np.sqrt(5)])
        self.assertAlmostEqual(float(f[0, 31]), np.dot(um / um.sum(), [2, 4]), places=5)
        self.assertAlmostEqual(float(f[0, 49]), np.dot(ue / ue.sum(), [3, 7]), places=5)
        self.assertAlmostEqual(float(f[0, 62]), .4, places=6)
        self.assertGreater(float(f[0, 65]), 0.)  # full-station release information survives
        self.assertAlmostEqual(float(f[1, 62]), np.dot(np.array([1, 1 / np.sqrt(2)]) /
            (1 + 1 / np.sqrt(2)), [.2, .8]), places=6)
        self.assertFalse(f[0, SLICES['candidate']].any())
        self.assertFalse(f[2:].any())
        np.testing.assert_array_equal(targets[1], [1, 1])
        for name in ('own', 'candidate', 'mcs_mean', 'ev_mean', 'fcs_mean'):
            self.assertFalse(f[:, SLICES[name]][:, -4:].any())

    def test_population_permutation_and_weight_scaling_leave_mean_unchanged(self):
        w, own, obs, raw, intentions = self.fixture()
        with patch('experiments.baselines.sa_madrl_m.features.distance', euclid):
            before, _ = candidate_features(w, own, obs, raw, intentions, .001, .75)
            w.MCSs = [w.MCSs[i] for i in [2, 0, 1]]
            w.FCSs = list(reversed(w.FCSs)); w.EVs = list(reversed(w.EVs))
            after, _ = candidate_features(w, own, obs, (raw[0][[2, 0, 1]], raw[1][::-1], raw[2][::-1]), intentions, .001, .75)
        np.testing.assert_allclose(before, after, rtol=1e-6)
        np.testing.assert_allclose(weighted_mean([[1, 2], [3, 4]], [1, 3], 2),
                                   weighted_mean([[1, 2], [3, 4]], [10, 30], 2))

    def test_empty_zero_and_remote_populations_do_not_leak_into_input(self):
        w, own, obs, raw, intentions = self.fixture()
        for other in w.MCSs[1:]: other.pos = [30, 30]
        for vehicle in w.EVs: vehicle.is_quasi = False
        for station in w.FCSs: station.pos = [30, 30]
        with patch('experiments.baselines.sa_madrl_m.features.distance', euclid):
            f, _ = candidate_features(w, own, obs, raw, intentions, .001, .75)
        self.assertFalse(f[:, 31:72].any())
        np.testing.assert_array_equal(weighted_mean([[1, 2]], [0], 2), [0, 0])
        with self.assertRaises(ValueError): weighted_mean([[1, 2]], [-1], 2)
        with self.assertRaises(ValueError):
            candidate_features(w, own, obs, raw, intentions, 0, .75)

    def test_scalar_shared_q_is_candidate_permutation_equivariant(self):
        network = QNetwork(); x = torch.randn(3, 10, INPUT_DIM); order = torch.randperm(10)
        torch.testing.assert_close(network(x[:, order]), network(x)[:, order])
        self.assertEqual(sum(p.numel() for p in network.parameters()), 1981)

    def test_intention_interruption_no_revival_and_continuous_idle_retention(self):
        own = mcs(1, (0, 0), 100); world = NS(MCSs=[own]); intents = Intentions(world)
        intents.targets[1] = (1., 1.); intents.prune({})
        self.assertIn(1, intents.targets)
        own.is_idle = False; own.is_task = True; intents.prune({})
        own.is_idle = True; own.is_task = False; own.pos = [2., 2.]; intents.prune({})
        self.assertNotIn(1, intents.targets)
        intents.targets[1] = (1., 1.)
        intents.prune({1: NS(mode='Recharge')})  # request with no slot yet
        self.assertNotIn(1, intents.targets)
        intents.targets[1] = (1., 1.); intents.prune({}, interrupted={1})
        self.assertNotIn(1, intents.targets)  # task/recharge completed within the step

    def test_delayed_credit_owners_real_duration_and_serve_boundary(self):
        ep = Episode(); marker = object()
        ep.rows = [dict(observation=marker, decision_id=d, mcs_id=1, serve_id=s, step=t)
                   for d, s, t in [(1, 1, 0), (2, 1, 2), (3, 2, 5)]]
        credits = [dict(event_id='late_after_boundary', decision_id=1, step=6, reward=2.),
                   dict(event_id='second', decision_id=2, step=3, reward=-1.)]
        ep.finish(credits, {1: 4, 2: 8}, 8, .9)
        self.assertAlmostEqual(ep.rows[0]['reward'], 2 * .9 ** 6)
        self.assertAlmostEqual(ep.rows[0]['discount'], .9 ** 2)
        self.assertIs(ep.rows[0]['next_observation'], marker)
        self.assertTrue(ep.rows[1]['terminal']); self.assertTrue(ep.rows[2]['terminal'])
        self.assertEqual(sum(r['undiscounted_reward'] for r in ep.rows), 1.)
        with self.assertRaises(RuntimeError): ep.finish([], {}, 8, .9)

    def test_settled_td_uses_target_max_mask_discount_and_empty_slot_clock(self):
        agent = Agent(learning_rate=1e-6)
        for parameter in agent.online.parameters(): parameter.data.zero_()
        f = np.zeros((10, INPUT_DIM), np.float32); f[:3, 0] = [2, 5, 1000]
        observation = Observation(f, np.array([True, True] + [False] * 8))
        ep = Episode()
        ep.rows = [dict(observation=observation, action=0, step=0, reward=1., discount=.81,
                        next_observation=observation, terminal=False)]
        with self.assertRaises(RuntimeError): learn_episode(agent, ep, 2, Config())
        ep.settled = True
        with patch.object(agent.target, 'forward', side_effect=lambda values: values[..., 0]):
            metrics = learn_episode(agent, ep, 2, replace(Config(), target_interval=2))
        self.assertAlmostEqual(metrics['td_loss'], (1 + .81 * 5) ** 2, places=4)
        self.assertEqual(agent.environment_steps, 2); self.assertEqual(agent.target_copies, 1)
        self.assertEqual(agent.gradient_steps, 1)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in agent.target.parameters()))

    def test_full200_raw_nodes_actions_physics_and_local_reward_match_reference(self):
        torch.manual_seed(42)
        agent = Agent(); mine = TrainingEngine(42, 200, RewardConfig()); ref = ReferenceEngine(42, 200, RewardConfig())
        count = messages = stale = 0; announced = {}
        class Forced:
            def decide(self, observations, *args, **kwargs):
                self.observations = observations
                return prepared.selected, [0.] * len(observations), [0.] * len(observations)
        forced = Forced()
        def checked_features(world, own, obs, raw, intentions, floor, remaining):
            nonlocal messages, stale
            # Check when a neighbor is READ, before this step's publication can
            # overwrite an old target and hide the lifecycle regression.
            for other in world.MCSs:
                if (other.id != own.id and available(other)
                        and distance(own.pos, other.pos) <= 3. and other.id in intentions):
                    messages += 1
                    stale += int(mine.step - announced[other.id] > 1
                                 and distance(other.pos, intentions[other.id]) > .001)
            return candidate_features(world, own, obs, raw, intentions, floor, remaining)
        for _ in range(200):
            with patch.object(OptimizedGraphSnapshotBuilder, '_relations', side_effect=AssertionError('graph construction')), patch(
                'experiments.baselines.sa_madrl_m.observation.candidate_features', side_effect=checked_features):
                prepared = mine.prepare(agent, greedy=True)
            reference = ref.prepare(forced, greedy=True)
            self.assertEqual(prepared.actions, reference.actions)
            count += len(prepared.selected)
            # All three raw populations match the reference snapshot before aggregation.
            if forced.observations:
                snapshot = forced.observations[0]['low_self_state'][1:]
                cursor = 0
                for raw, n, width in zip(mine.world.obs_builder.graph_builder.raw, [10, 5, 300], [18, 10, 13]):
                    expected = snapshot[cursor:cursor + n * width].reshape(n, width).copy()
                    expected[:, -4:] = 0
                    np.testing.assert_array_equal(raw, expected)
                    cursor += n * width
            for a, b in zip(prepared.observations, forced.observations):
                np.testing.assert_array_equal(a['low_candidates'], b['low_candidates'])
                np.testing.assert_array_equal(a['low_candidate_mask'], b['low_candidate_mask'])
            for obs in prepared.observations:
                announced[obs['mf_mcs_id']] = mine.step
            done = mine.execute(prepared)
            self.assertEqual(done, ref.execute(reference))
            self.assertEqual(physical_state(mine), physical_state(ref))
            self.assertEqual(mine.ledger.rows, ref.ledger.rows)
            if done: break
        self.assertEqual(mine.step, 200); self.assertGreater(messages, 0); self.assertEqual(stale, 0)
        print(f'SA_MADRL_M_RAW_PARITY seed42 steps200 decisions={count}; raw MCS/FCS/EV + masks/actions/physics/ledger identical; neighbor_messages={messages}, stale={stale}', flush=True)

    def test_full200_inference_matches_training_inputs_and_never_uses_reward_or_target(self):
        torch.manual_seed(43)
        agent = Agent(); policy = InferenceAgent(agent.online)
        with patch.object(Ledger, '__init__', side_effect=AssertionError('inference ledger')):
            infer = InferenceEngine(43, 200)
        train = TrainingEngine(43, 200, RewardConfig())
        class Capture:
            def choose(self, observations, time):
                self.observations = observations
                return policy.choose(observations, time)
        capture = Capture()
        for _ in range(200):
            with patch.object(agent.target, 'forward', side_effect=AssertionError('inference target')):
                a = infer.prepare(capture)
            b = train.prepare(agent, greedy=True)
            for x, y in zip(capture.observations, b.observations):
                np.testing.assert_array_equal(x['mf_features'], y['mf_features'])
            self.assertEqual(a.actions, [{k: v for k, v in action.items() if k not in
                                        ('low_decision_id', 'low_candidate_priority_reward')} for action in b.actions])
            done = infer.execute(a)
            self.assertEqual(done, train.execute(b)); self.assertEqual(physical_state(infer), physical_state(train))
            if done: break
        self.assertFalse(hasattr(infer, 'ledger')); self.assertEqual(agent.environment_steps, 0)

    def test_training_reconciles_all_credit_and_only_learns_after_collection(self):
        torch.manual_seed(42)
        agent = Agent(); cfg = replace(Config(), max_steps=12)
        calls = []
        original = agent.decide
        def checked(*args, **kwargs):
            calls.append(agent.gradient_steps)
            return original(*args, **kwargs)
        with patch.object(agent, 'decide', side_effect=checked):
            row, ep, engine = collect(agent, cfg, 1, details=True)
        self.assertTrue(all(v == 0 for v in calls))
        self.assertGreater(row['learner_steps'], 0)
        self.assertEqual(agent.environment_steps, 12)
        self.assertAlmostEqual(row['reward_reconcile_error'], 0.)
        self.assertAlmostEqual(row['actual_operating_cost'], row['routed_operating_cost'] + row['unassigned_operating_cost'])
        self.assertTrue(ep.settled)
        self.assertEqual(set(r['decision_id'] for r in ep.rows), engine.ledger.known_decisions)

    def test_exact_resume_online_target_optimizer_and_training_clock(self):
        args = ['--device', 'cpu', '--max-steps', '4', '--eval-count', '1', '--eval-every', '1', '--checkpoint-every', '1']
        results = bootstrap.HERE / 'results'; results.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=results, prefix='resume_test_') as tmp, redirect_stdout(io.StringIO()):
            resumed, full = Path(tmp) / 'resumed', Path(tmp) / 'continuous'
            main(args + ['--episodes', '1', '--output-dir', str(resumed)])
            main(args + ['--episodes', '2', '--output-dir', str(resumed), '--resume', str(resumed / 'checkpoints/latest_model.pt')])
            main(args + ['--episodes', '2', '--output-dir', str(full)])
            a, meta = Agent.restore(resumed / 'checkpoints/latest_model.pt'); b, _ = Agent.restore(full / 'checkpoints/latest_model.pt')
            self.assertEqual(meta['source_sha256'], source_hashes())
            for left, right in [(a.online, b.online), (a.target, b.target)]:
                for key, value in left.state_dict().items():
                    torch.testing.assert_close(value, right.state_dict()[key], rtol=0, atol=0)
            for key in ('environment_steps', 'gradient_steps', 'target_copies'):
                self.assertEqual(getattr(a, key), getattr(b, key))
            for key, value in a.optimizer.state_dict()['state'].items():
                for name, tensor in value.items():
                    torch.testing.assert_close(tensor, b.optimizer.state_dict()['state'][key][name], rtol=0, atol=0)
            policy, _ = InferenceAgent.load(resumed / 'checkpoints/latest_model.pt')
            self.assertFalse(hasattr(policy, 'optimizer')); self.assertFalse(hasattr(policy, 'target'))

    def test_configs_and_checkpoint_schema_prevent_mixing_or_scene_leakage(self):
        for cfg in [replace(Config(), seed=4100, episodes=1), replace(Config(), eval_seed=42),
                    replace(Config(), gamma=0), replace(Config(), distance_floor_km=0)]:
            with self.assertRaises(ValueError): validate(cfg)
        self.assertEqual(asdict(Config().reward), asdict(RewardConfig()))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'wrong.pt'; agent = Agent(); agent.save(p, {})
            data = torch.load(p, weights_only=False); data['schema'] = dict(SCHEMA, input_dim=66)
            torch.save(data, p)
            with self.assertRaises(ValueError): InferenceAgent.load(p)
            with self.assertRaises(ValueError): Agent.restore(p)


if __name__ == '__main__':
    unittest.main()
