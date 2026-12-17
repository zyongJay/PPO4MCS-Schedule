"""Forecast reuse, exact local simulator/credit parity, PPO and restart checks."""
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from .. import bootstrap
from ..forecasting.adapter import load_forecaster, ForecastSession, RegionalStatistics
from ..environment.local import TrainingEngine
from ..policy.model import Agent, Actor, Critic
from ..policy.observation import Observation, SCHEMA
from ..rollout import Buffer, collect
from ..train import Config, main, source_hashes
from ..inference import InferenceAgent, InferenceEngine
from ..artifacts import sha256, validate_forecast_sources
from ..runtime_artifacts import capture_logs
from experiments.baselines.nodeonly.model import Actor as NodeActor, Critic as NodeCritic
from experiments.baselines.nodeonly.observation import NodeSnapshotBuilder
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.common.test_baselines import physical_state
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics
from node_features_v15 import OptimizedGraphSnapshotBuilder
from observation_v15 import GlobalSignedGraphSnapshotBuilder
from lo_env import Engine
from lo_reward import Ledger, RewardConfig
from core import EV
from po_ppo import update
from metrics_v15_xorsgcn import episode_business_metrics


def no_graphs():
    stack = ExitStack()
    for cls, method in ((NodeSnapshotBuilder, 'build'), (NodeSnapshotBuilder, 'counts'),
                        (OptimizedGraphSnapshotBuilder, 'build'),
                        (GlobalSignedGraphSnapshotBuilder, '_relations'),
                        (GlobalSignedGraphSnapshotBuilder, '_edge_bits')):
        stack.enter_context(patch.object(cls, method, side_effect=AssertionError('Built policy graph/counts')))
    return stack


def reference_physical_state(engine):
    state = physical_state(engine)
    # The new runner adds the five standard KPI diagnostics to current;
    # compare the original business fields and every physical field identically.
    state['current'] = episode_business_metrics(engine.world)
    return state


class ReferenceAdapter:
    def __init__(self, agent, engine):
        self.agent, self.engine = agent, engine
        self.builder = Observation(engine.world, agent.forecaster)

    def decide(self, observations, *args, **kwargs):
        self.builder.set_decision_context(self.engine.phases)
        converted = []
        for original in observations:
            mcs = self.engine.world.MCSs[int(original['low_self_state'][0])]
            obs = self.builder.obs_mcs(mcs)
            for key in ('candidate_ids', 'low_candidate_mask', 'high_action_mask'):
                np.testing.assert_array_equal(obs[key], original[key])
            np.testing.assert_array_equal(obs['low_candidates'][:, 9:], original['low_candidates'][:, 7:10])
            converted.append(obs)
        return self.agent.decide(converted, *args, **kwargs)


class ForecastMAPPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.forecaster = load_forecaster()
        cls.predictor_hash = sha256(cls.forecaster.directory / 'lightgbm.txt')

    def test_full200_actions_physics_credits_and_primitive_features_match_reference(self):
        torch.manual_seed(42)
        agent = Agent(forecaster=self.forecaster)
        with no_graphs():
            mine = TrainingEngine(42, 200, RewardConfig(), self.forecaster)
        reference = Engine(42, 200, RewardConfig())
        adapter = ReferenceAdapter(agent, reference)
        self.assertEqual(initial_world_hash(mine.world), initial_world_hash(reference.world))
        decisions = 0
        for _ in range(200):
            with no_graphs():
                a = mine.prepare(agent)
            b = reference.prepare(adapter)
            self.assertEqual(a.actions, b.actions)
            np.testing.assert_array_equal(a.global_state, b.global_state)
            np.testing.assert_array_equal(a.context, b.context)
            for obs in a.observations:
                self.assertEqual(obs['low_self_state'].shape, (19,))
                self.assertEqual(obs['low_candidates'].shape, (10, 12))
                self.assertFalse(obs['low_candidates'][~obs['low_candidate_mask'], :9].any())
                np.testing.assert_array_equal(obs['low_self_state'][-5:], mine.world.obs_builder.forecast.prediction)
                decisions += 1
            with no_graphs():
                done = mine.execute(a)
            self.assertEqual(done, reference.execute(b))
            adapter.builder.forecast.advance(reference.world)
            self.assertEqual(reference_physical_state(mine), reference_physical_state(reference))
            self.assertEqual(mine.ledger.rows, reference.ledger.rows)
            self.assertEqual(mine.business_events, reference.business_events)
            for key, value in reference.current.items():
                self.assertEqual(mine.current[key], value, key)
            if done:
                break
        self.assertEqual(mine.step, 200)
        self.assertGreater(decisions, 0)
        self.assertEqual(mine.world.obs_builder.forecast.errors.count, 995)
        print('PARITY200 decisions=', decisions, flush=True)

    def test_frozen_semantics_slot_types_history_and_causal_scoring(self):
        validate_forecast_sources(self.forecaster.metadata['forecast_semantics_sha256'])
        engine = TrainingEngine(43, 4, RewardConfig(), self.forecaster)
        session = engine.world.obs_builder.forecast
        snapshot = session.statistics.history[-1]
        expected = [sum(isinstance(t, EV) for t in f.slot_target) for f in engine.world.FCSs]
        np.testing.assert_array_equal(snapshot.rows[:, 1], expected)
        self.assertEqual(session.statistics.features(200).shape, (5, 88))
        before = session.statistics.features(200).copy()
        # Forecast input never reads unreached future track entries.
        for ev in engine.world.EVs:
            if len(ev.track) > ev.track_index + 2:
                ev.track[-1] = [0., 0.]
        np.testing.assert_array_equal(before, session.statistics.features(200))
        with patch.object(self.forecaster, 'predict', wraps=self.forecaster.predict) as predict:
            session.advance(engine.world); session.advance(engine.world)
            self.assertEqual(predict.call_count, 0)
        self.assertEqual(session.errors.count, 0)
        new_scene = ForecastSession(engine.world, self.forecaster)
        self.assertEqual(len(new_scene.statistics.history), 1)
        self.assertEqual(new_scene.errors.count, 0)
        self.assertEqual(sha256(self.forecaster.directory / 'lightgbm.txt'), self.predictor_hash)

    def test_heads_forecast_gradient_padding_and_no_auxiliary(self):
        torch.manual_seed(12)
        agent = Agent(forecaster=self.forecaster)
        self.assertIs(Actor.forward, NodeActor.forward)
        self.assertIs(Critic.forward, NodeCritic.forward)
        cfg = replace(Config(), max_steps=24, epochs=1, minibatch=64, microbatch=16)
        with no_graphs():
            row, buffer, credits, _ = collect(agent, cfg, 1)
            b = buffer.batch(range(min(8, len(buffer))), 'cpu')
            states = b['states'].clone().requires_grad_()
            logits, aux = agent.actor(states, b['candidates'], b['context'])
            self.assertIsNone(aux)
            logits.sum().backward()
            self.assertGreater(float(states.grad[:, -5:].abs().sum()), 0.)
            changed = b['context'].clone(); changed[:, 1:] += 10
            torch.testing.assert_close(agent.actor(b['states'], b['candidates'], changed)[0],
                                       agent.actor(b['states'], b['candidates'], b['context'])[0], rtol=0, atol=0)
            self.assertTrue((agent.distribution(logits, b['mask']).probs[~b['mask']] == 0).all())
            metrics = update(agent, buffer, cfg, 1)
        self.assertLess(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        self.assertEqual(metrics['auxiliary_loss'], 0.)
        self.assertEqual(metrics['auxiliary_observed'], 0)
        self.assertAlmostEqual(row['reward_reconcile_error'], 0.)
        self.assertAlmostEqual(row['margin_reconcile_error'], 0.)
        self.assertAlmostEqual(sum(e['reward'] for e in credits), sum(r['undiscounted_reward'] for r in buffer.rows))
        self.assertFalse(set(map(id, agent.actor.parameters())) & set(map(id, agent.critic.parameters())))
        self.assertEqual(sha256(self.forecaster.directory / 'lightgbm.txt'), self.predictor_hash)

    def test_actor_only_full200_matches_training_without_reward_critic(self):
        torch.manual_seed(42)
        agent = Agent(forecaster=self.forecaster)
        ia = InferenceAgent(agent.actor, 'cpu')
        with no_graphs(), patch.object(Ledger, '__init__', side_effect=AssertionError('Inference reward')):
            inference = InferenceEngine(43, 200, self.forecaster)
        training = TrainingEngine(43, 200, RewardConfig(), self.forecaster)
        movement = MovementCost()
        for _ in range(200):
            with no_graphs(), patch.object(Ledger, '__init__', side_effect=AssertionError('Inference reward')), \
                 patch.object(agent.critic, 'forward', side_effect=AssertionError('Inference critic')):
                a = inference.prepare(ia)
                done = inference.execute(a)
                movement.observe(inference.world)
            b = training.prepare(agent, greedy=True)
            self.assertEqual(a.actions, [{k: v for k, v in action.items()
                if k not in ('low_decision_id', 'low_candidate_priority_reward')} for action in b.actions])
            self.assertEqual(done, training.execute(b))
            self.assertEqual(reference_physical_state(inference), reference_physical_state(training))
            if done:
                break
        self.assertFalse(hasattr(inference, 'ledger'))
        self.assertEqual(business_metrics(inference.world, movement)['mcs_cost'], training.current['mcs_cost'])
        self.assertEqual(inference.world.obs_builder.forecast.errors.metrics(),
                         training.world.obs_builder.forecast.errors.metrics())

    def test_checkpoint_resume_log_recovery_bit_exact_and_actor_loading(self):
        args = ['--device', 'cpu', '--max-steps', '5', '--episodes-per-update', '1',
                '--epochs', '1', '--minibatch', '16', '--microbatch', '8',
                '--eval-count', '1', '--eval-every', '1', '--checkpoint-every', '1']
        with tempfile.TemporaryDirectory(dir=bootstrap.HERE / 'results', prefix='restart_test_') as tmp, redirect_stdout(io.StringIO()):
            resumed, continuous = Path(tmp) / 'resumed', Path(tmp) / 'continuous'
            main(args + ['--episodes', '1', '--output-dir', str(resumed)])
            with (resumed / 'training_log.csv').open('a') as f:
                f.write('partial crash tail\n')
            main(args + ['--episodes', '2', '--output-dir', str(resumed), '--resume', str(resumed / 'checkpoints/latest_model.pt')])
            main(args + ['--episodes', '2', '--output-dir', str(continuous)])
            a = torch.load(resumed / 'checkpoints/latest_model.pt', weights_only=False)
            b = torch.load(continuous / 'checkpoints/latest_model.pt', weights_only=False)
            for group in ('actor', 'critic'):
                for key in a[group]:
                    torch.testing.assert_close(a[group][key], b[group][key], rtol=0, atol=0)
            loaded, meta = Agent.load(resumed / 'checkpoints/latest_model.pt', optimizers=True,
                                      forecaster=load_forecaster(resumed / 'forecaster'))
            ia, _ = InferenceAgent.load(resumed / 'checkpoints/latest_model.pt', 'cpu')
            self.assertEqual(meta['source_sha256'], source_hashes())
            self.assertEqual(meta['log_commits'], capture_logs(resumed))
            self.assertTrue(loaded.actor_optimizer.state)
            self.assertTrue((resumed / 'recovery').is_dir())
            self.assertTrue((resumed / 'convergence_curves.png').is_file())
            self.assertTrue((resumed / 'forecast_online_curves.png').is_file())
            for key in a['actor']:
                torch.testing.assert_close(ia.actor.state_dict()[key], a['actor'][key], rtol=0, atol=0)

    def test_protected_seeds_auxiliary_and_formal_defaults(self):
        for args in (['--seed', '4100', '--episodes', '1'], ['--success-coef', '.1']):
            with self.assertRaises(ValueError):
                main(['--device', 'cpu', *args])
        cfg = Config()
        self.assertEqual(asdict(cfg.reward), asdict(RewardConfig()))
        self.assertEqual((cfg.episodes, cfg.max_steps, cfg.episodes_per_update, cfg.epochs,
            cfg.minibatch, cfg.microbatch, cfg.actor_lr, cfg.critic_lr, cfg.entropy_coef),
            (1500, 200, 8, 5, 512, 128, 3e-4, 5e-4, .01))
        self.assertFalse(SCHEMA['graph'])


if __name__ == '__main__':
    unittest.main()
