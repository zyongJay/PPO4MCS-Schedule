"""Geometry adaptation, attention gradients, reward parity and resume checks."""
from copy import deepcopy
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

runtime = importlib.import_module('experiments.xor-attention.noprior_geometry.runtime')
runner = importlib.import_module('experiments.xor-attention.noprior_geometry.train')
learning = importlib.import_module('experiments.xor-attention.noprior_geometry.learning')
inference = importlib.import_module('experiments.xor-attention.noprior_geometry.inference')
from eg_auxiliary import edge_loss, sample_edges, supervision_plan
from po_rollout import collect as ppo_collect
from po_ppo import update as ppo_update
from xa_model import Agent as HistoricalAgent
from experiments.baselines.common.test_baselines import physical_state
from lo_env import Engine


class GeometryVariantTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.agent = runtime.Agent()
        self.cfg = replace(runner.Config(), max_steps=8, epochs=2, minibatch=128,
                           microbatch=32, edge_graphs_per_update=4, edge_pairs_per_relation=8,
                           edge_gradient_probe_every=1)

    def buffer(self, cfg=None):
        with runtime.activated():
            return learning.collect(self.agent, cfg or self.cfg, 1)[1]

    def test_same_network_scores_single_pass_and_graph_outputs(self):
        torch.manual_seed(42); reference = HistoricalAgent()
        for kind in ('actor', 'critic'):
            for key, value in getattr(self.agent, kind).state_dict().items():
                torch.testing.assert_close(value, getattr(reference, kind).state_dict()[key], rtol=0, atol=0)
        b = self.buffer().batch([0, 1], 'cpu')
        with torch.no_grad():
            expected = reference.actor(b['states'], b['candidates'], b['context'])
            with patch.object(self.agent.actor.graph_encoder, 'forward',
                              wraps=self.agent.actor.graph_encoder.forward) as forward:
                actual = self.agent.actor(b['states'], b['candidates'], b['context'], graph_rows=torch.tensor([0]))
                self.assertEqual(forward.call_count, 1)
        torch.testing.assert_close(expected[0], actual[0], rtol=0, atol=0)
        torch.testing.assert_close(expected[1], actual[1], rtol=0, atol=0)
        self.assertEqual(tuple(actual[2].shape), (1, 315, 64))

    def test_reference_thresholds_loss_contract_and_validation(self):
        cfg = runner.Config(); ref = runtime.REFERENCE_CONFIG
        runner.validate_config(cfg)
        for key in ('edge_coef', 'edge_positive_radius', 'edge_negative_radius', 'edge_radius_mode',
                    'edge_graphs_per_update', 'edge_pairs_per_relation', 'gamma', 'gae_lambda',
                    'actor_lr', 'critic_lr', 'epochs', 'minibatch', 'microbatch'):
            self.assertEqual(getattr(cfg, key), ref[key])
        self.assertEqual(cfg.model, 'xor_attention')
        self.assertEqual(cfg.success_coef, 0.)
        self.assertEqual(cfg.auxiliary_objective, 'signed_edge_geometry_v1')
        self.assertFalse(learning.CONTRACT['utility_loss'])
        for overrides in (dict(success_coef=.1), dict(auxiliary_objective='action_utility_v1'),
                          dict(raw_feature_mask='none'), dict(edge_radius_mode='calibrate'),
                          dict(geometry_reference_sha256='changed'), dict(seed=4100, episodes=1)):
            with self.assertRaises(ValueError): runner.validate_config(replace(cfg, **overrides))

    def test_geometry_gradients_reach_attention_not_task_heads_or_critic(self):
        b = self.buffer().batch([0], 'cpu')
        graph = b['states'][0, 1:].numpy()
        sample = sample_edges(graph, np.random.default_rng(17), 32)
        self.assertGreater(len(sample.pairs), 0)
        self.assertEqual(len(sample.pairs), len(np.unique(sample.pairs, axis=0)))
        self.assertTrue(np.all(sample.pairs[:, 0] < sample.pairs[:, 1]))
        optimizer = torch.optim.SGD(self.agent.actor.graph_encoder.parameters(), lr=.01)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            _, _, nodes = self.agent.actor(b['states'], b['candidates'], b['context'], graph_rows=torch.tensor([0]))
            loss, _ = edge_loss(nodes[0], sample, self.cfg)
            self.assertGreater(float(loss.detach()), 0.)
            loss.backward()
            for layer in self.agent.actor.graph_encoder.layers:
                self.assertGreater(float(layer.W_B.weight.grad.abs().sum()), 0.)
                self.assertGreater(float(layer.W_U.weight.grad.abs().sum()), 0.)
                self.assertGreater(float(layer.query.weight.grad.abs().sum()), 0.)
                if step:
                    self.assertGreater(float(layer.key.weight.grad.abs().sum()), 0.)
            optimizer.step()
        for module in (self.agent.actor.mcs_projection, self.agent.actor.ev_projection,
                       self.agent.actor.relation_bias, self.agent.actor.stay_cost, self.agent.critic):
            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_full_scene_same_physics_reward_gae_as_masked_ppo(self):
        cfg = replace(self.cfg, max_steps=200)
        with runtime.activated():
            a, buf, credits, business = learning.collect(self.agent, cfg, 1)
            b, ref, ref_credits, ref_business = ppo_collect(
                self.agent, replace(cfg, auxiliary_objective='none'), 1)
        for key in a:
            if key != 'rollout_seconds': self.assertEqual(a[key], b[key], key)
        self.assertEqual(credits, ref_credits); self.assertEqual(business, ref_business)
        for x, y in zip(buf.rows, ref.rows):
            for key in ('action', 'old_log_prob', 'value', 'advantage', 'return_target', 'mc_return'):
                self.assertEqual(x[key], y[key], key)
            self.assertFalse(any(k.startswith(('utility_', 'success_target')) for k in x))
        for graph in buf.graphs:
            state = np.r_[0., graph]
            np.testing.assert_array_equal(state, runtime.mask_states(state))

    def test_ppo_update_one_owner_per_graph_and_weighted_loss(self):
        buf = self.buffer(); plan = supervision_plan(buf, self.cfg, 1)
        self.assertEqual(len(plan), self.cfg.edge_graphs_per_update)
        self.assertEqual(len({buf.rows[i]['graph_id'] for i in plan}), len(plan))
        metrics = learning.update(self.agent, buf, self.cfg, 1)
        self.assertLessEqual(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        self.assertEqual(metrics['edge_graph_evaluations'], len(plan) * self.cfg.epochs)
        self.assertGreater(metrics['auxiliary_loss'], 0.)
        self.assertEqual(metrics['auxiliary_coefficient'], .01)
        self.assertGreater(metrics['edge_probe_aux_grad_norm'], 0.)
        self.assertAlmostEqual(metrics['actor_total_loss'], metrics['actor_loss']
                               - self.cfg.entropy_coef * metrics['entropy']
                               + .01 * metrics['auxiliary_loss'], places=5)

    def test_zero_coefficient_matches_ppo_and_checkpoint_inference(self):
        cfg = replace(self.cfg, edge_coef=0.)
        reference = deepcopy(self.agent); buf = self.buffer(cfg)
        learning.update(self.agent, deepcopy(buf), cfg, 1)
        ppo_update(reference, deepcopy(buf), replace(cfg, auxiliary_objective='none'), 1)
        for kind in ('actor', 'critic'):
            for key, value in getattr(self.agent, kind).state_dict().items():
                torch.testing.assert_close(value, getattr(reference, kind).state_dict()[key], rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            self.agent.save(path, dict(config=asdict(cfg), episode=1))
            loaded, _ = runtime.Agent.load(path, optimizers=True)
            self.assertTrue(loaded.actor_optimizer.state)
            with self.assertRaises(ValueError): runtime.masked.Agent.load(path)
            policy, _ = inference.InferenceAgent.load(path)
            mine, ref = inference.InferenceEngine(43), Engine(43, 200, cfg.reward)
            ref.world.obs_builder = runtime.ObservationBuilder(ref.world)
            a, b = mine.prepare(policy), ref.prepare(loaded, greedy=True)
            self.assertEqual([x.get('low_candidate_id') for x in a.actions],
                             [x.get('low_candidate_id') for x in b.actions])
            self.assertEqual(mine.execute(a), ref.execute(b))
            self.assertEqual(physical_state(mine), physical_state(ref))

    def test_training_metadata_calibration_record_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            runner.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '1',
                         '--max-steps', '8', '--episodes-per-update', '1', '--epochs', '1',
                         '--minibatch', '128', '--microbatch', '32', '--eval-count', '1',
                         '--edge-graphs-per-update', '4', '--edge-pairs-per-relation', '8'])
            cfg = json.loads((output / 'config.json').read_text())
            self.assertEqual(cfg['experiment_version'], runtime.VERSION)
            self.assertEqual(cfg['raw_features'], runtime.SCHEMA)
            self.assertEqual(cfg['edge_coef'], .01)
            self.assertFalse(cfg['auxiliary_contract']['utility_loss'])
            self.assertEqual(cfg['edge_calibration_sha256'], runner.sha256(output / 'edge_calibration.json'))
            checkpoint = output / 'checkpoints/latest_model.pt'
            runner.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '2',
                         '--resume', str(checkpoint)])
            self.assertEqual(json.loads((output / 'completed.json').read_text())['episode'], 2)
            with self.assertRaises(ValueError):
                runner.main(['--device', 'cpu', '--output-dir', str(output), '--resume', str(checkpoint),
                             '--edge-coef', '.02'])


if __name__ == '__main__':
    unittest.main()
