"""Matched initialization, product truth table, original interactions and PPO."""
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import runtime, train, inference
from .. import test_interactions as cross_tests
from experiments.candidate_supply_demand_v1.product_attention import test_product as route_tests
from experiments.candidate_supply_demand_v1.evaluation import evaluate as protocol
from xa_encoder import XorAttentionLayer
from lo_env import Engine


class ProductInteractionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.cfg = replace(train.Config(), max_steps=8, epochs=2, minibatch=128, microbatch=32)
        self.agent = runtime.Agent()

    def tensors(self, seed=42):
        prepared = Engine(seed, 200, self.cfg.reward).prepare(self.agent, greedy=True)
        tensor = lambda xs: torch.as_tensor(np.asarray(xs), dtype=torch.float32)
        return (tensor([o['low_self_state'] for o in prepared.observations]),
                tensor([o['low_candidates'] for o in prepared.observations]),
                tensor(np.broadcast_to(prepared.context, (len(prepared.observations), 5)).copy()))

    def test_only_routing_configuration_changes_and_old_sources_unchanged(self):
        saved = json.loads((runtime.control.OUTPUT / 'config.json').read_text())
        for key, value in asdict(train.Config()).items():
            if key not in ('model', 'routing_rule'):
                self.assertEqual(value, saved[key], key)
        self.assertEqual(saved['source_sha256'], train.parent.source_hashes())
        current = train.source_hashes()
        self.assertTrue(all(current[path] == digest for path, digest in saved['source_sha256'].items()))
        self.assertIn(str(Path(runtime.routing.__file__).relative_to(runtime.ROOT)), current)
        self.assertEqual(train.AGGREGATION_CONFIG['readout'], train.parent.AGGREGATION_CONFIG['readout'])
        differences = {k for k in train.AGGREGATION_CONFIG
                       if train.AGGREGATION_CONFIG[k] != train.parent.AGGREGATION_CONFIG[k]}
        self.assertEqual(differences, {'version', 'routing', 'keys_and_values'})
        train.validate_config(train.Config())
        for changes in (dict(model=runtime.control.MODEL), dict(routing_rule='xor'),
                        dict(readout_version='wrong'), dict(success_coef=.01), dict(edge_coef=.01),
                        dict(raw_feature_mask='masked'), dict(seed=4100, episodes=1)):
            with self.assertRaises(ValueError):
                train.validate_config(replace(train.Config(), **changes))

    def test_all_parameters_rng_and_optimizer_references_match_xor(self):
        product_rng = torch.get_rng_state()
        torch.manual_seed(42)
        xor = runtime.control.Agent()
        self.assertTrue(torch.equal(product_rng, torch.get_rng_state()))
        for name, expected in (('actor', 65221), ('critic', 82721)):
            own, ref = getattr(self.agent, name), getattr(xor, name)
            self.assertEqual(sum(p.numel() for p in own.parameters()), expected)
            self.assertEqual(list(own.state_dict()), list(ref.state_dict()))
            for key, value in own.state_dict().items():
                torch.testing.assert_close(value, ref.state_dict()[key], rtol=0, atol=0)
            self.assertIs(type(own.graph_encoder.layers[0]), XorAttentionLayer)
            self.assertIs(type(own.graph_encoder.layers[1]), runtime.routing.ProductAttentionLayer)
            self.assertFalse(any(isinstance(m, (torch.nn.Dropout, torch.nn.modules.batchnorm._BatchNorm))
                                 for m in own.modules()))
            optimizer = getattr(self.agent, name + '_optimizer')
            self.assertEqual([id(p) for group in optimizer.param_groups for p in group['params']],
                             [id(p) for p in own.parameters()])
        self.assertIs(runtime.Actor.forward, runtime.control.Actor.forward)
        self.assertIs(runtime.Actor.readout_features, runtime.control.Actor.readout_features)
        self.assertNotEqual(runtime.control.control.Actor, runtime.Actor)

    def test_four_paths_follow_product(self):
        route_tests.ProductTests.test_four_sign_paths_follow_product(self)

    def test_queries_keys_values_and_parameter_identity_follow_product(self):
        route_tests.ProductTests.test_second_layer_rebinds_parameters_and_routes_q_k_v_correctly(self)

    def test_first_layer_same_second_layer_differs_in_actor_and_critic(self):
        torch.manual_seed(42)
        xor = runtime.control.Agent()
        states, _, _ = self.tensors()
        with torch.no_grad():
            own = self.agent.actor.graph_encoder.stages(states)
            reference = xor.actor.graph_encoder.stages(states)
            torch.testing.assert_close(own.first_b, reference.first_b, rtol=0, atol=0)
            torch.testing.assert_close(own.first_u, reference.first_u, rtol=0, atol=0)
            self.assertFalse(torch.allclose(own.second_b, reference.second_b))
            self.assertFalse(torch.allclose(own.second_u, reference.second_u))
            a = self.agent.critic.graph_encoder.encode_channels(states)
            b = xor.critic.graph_encoder.encode_channels(states)
            self.assertTrue(any(not torch.allclose(x, y) for x, y in zip(a, b)))

    def test_cross_product_absolute_difference_formula_and_gradients(self):
        cross_tests.InteractionTests.test_pair_formula_and_finite_gradients(self)

    def test_stay_padding_and_mask_gradients_unchanged(self):
        cross_tests.InteractionTests.test_stay_reuses_original_tokens_padding_features_and_gradients_zero(self)

    def test_candidate_permutation_and_mixed_graph_batch_isolation(self):
        cross_tests.InteractionTests.test_candidate_permutation_and_mixed_graph_batch_isolation(self)

    def test_ev_renumbering_invariance(self):
        cross_tests.InteractionTests.test_ev_order_permutation_invariance(self)

    def test_real_ppo_replay_zero_auxiliary_updates_graph_and_interactions(self):
        cross_tests.InteractionTests.test_real_ppo_replay_zero_auxiliary_updates_new_and_old_parameters(self)

    def test_full200_native_training_reward_free_inference_parity(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'model.pt'
            cfg = train.Config()
            self.agent.save(checkpoint, dict(config=asdict(cfg)))
            policy, _ = inference.InferenceAgent.load(checkpoint)
            with patch.multiple(protocol, runtime=runtime, inference=inference):
                result = protocol.parity(policy, dict(path=checkpoint, cfg=cfg))
            self.assertEqual(result['steps'], 200)
            self.assertTrue(result['all_five_context_fields_equal'])
            self.assertTrue(result['native_Agent_actions_equal'])
            self.assertTrue(result['observations_and_physics_equal'])
            self.assertTrue(result['nonzero_neighbor_counts_observed'])

    def test_native_entry_save_load_resume_version_and_output_isolation(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as captured:
            output = Path(directory) / 'run'
            train.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '1',
                        '--max-steps', '8', '--episodes-per-update', '1', '--epochs', '1',
                        '--minibatch', '128', '--microbatch', '32', '--eval-count', '1'])
            config = json.loads((output / 'config.json').read_text())
            self.assertEqual(config['source_sha256'], train.source_hashes())
            self.assertEqual(config['aggregation']['readout'], train.parent.AGGREGATION_CONFIG['readout'])
            self.assertEqual(config['aggregation']['routing'], 'positive_preserves_B_U_negative_switches_B_U')
            self.assertEqual((config['actor_parameters'], config['critic_parameters']), (65221, 82721))
            self.assertTrue((output / 'convergence_curves.png').is_file())
            checkpoint = output / 'checkpoints/latest_model.pt'
            agent, _ = runtime.Agent.load(checkpoint, optimizers=True)
            self.assertTrue(agent.actor_optimizer.state)
            self.assertTrue(agent.critic_optimizer.state)
            policy, _ = inference.InferenceAgent.load(checkpoint)
            for name in ('actor', 'critic'):
                self.assertIs(type(getattr(agent, name).graph_encoder.layers[1]), runtime.routing.ProductAttentionLayer)
            states, candidates, context = self.tensors()
            agent.actor.eval()
            with torch.no_grad():
                torch.testing.assert_close(agent.actor(states, candidates, context)[0],
                    policy.actor(states, candidates, context)[0], rtol=2e-6, atol=2e-7)
            with self.assertRaises(ValueError):
                runtime.control.Agent.load(checkpoint)
            with self.assertRaises(ValueError):
                runtime.Agent.load(runtime.control.OUTPUT / 'checkpoints/latest_model.pt')
            with self.assertRaises(ValueError):
                inference.InferenceAgent.load(runtime.control.OUTPUT / 'checkpoints/latest_model.pt')
            with self.assertRaises(ValueError):
                train.main(['--device', 'cpu', '--output-dir', str(runtime.control.OUTPUT), '--episodes', '1'])
            train.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '2', '--resume', str(checkpoint)])
            self.assertEqual(json.loads((output / 'completed.json').read_text())['episode'], 2)
            self.assertIn('COMPLETE', captured.getvalue())


if __name__ == '__main__':
    unittest.main()
