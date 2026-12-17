"""GCN 32->104->64 control: synthetic tensors only, never create a World."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from agent_v15_gcn_fresh import (FreshGCNAgent, FreshGCNEncoder, FreshGCNLayer,
    NormalizedGCNAdjacency, AGGREGATION_CONFIG, AGGREGATION_CONFIG_32)
from agent_v15_xorsgcn import V15XorSGCNAgent
from node_features_v15 import OPTIMIZED_SCHEMA
from test_verify_xorsgcn_width32 import synthetic_inputs
from trainer_v15_xorsgcn import parse_args, resolve_model_args, training_config, main
from train_v15_gcn_fresh import MODEL_SPEC
from test_verify_training_artifacts_v15 import empty_collection
from world import World


class GCNWidth32Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.guard = patch.object(World, '__init__', side_effect=AssertionError('No simulation allowed'))
        self.guard.start()
        self.addCleanup(self.guard.stop)
        torch.manual_seed(42)
        self.agent = FreshGCNAgent(20, node_features='optimized')

    def test_new_feature_widths_heads_and_parameter_budget_match_xor(self):
        agent, xor = self.agent, V15XorSGCNAgent(20, node_features='optimized')
        self.assertEqual(agent.feature_schema, xor.feature_schema)
        self.assertEqual(agent.feature_schema, OPTIMIZED_SCHEMA)
        self.assertEqual((agent.graph_input_dim, agent.graph_hidden_dim, agent.graph_output_dim, agent.task_dim),
                         (32, 104, 64, 32))
        for net in (agent.low_actor, agent.low_critic):
            encoder = net.graph_encoder
            self.assertEqual(encoder.raw_node_dims, (18, 10, 13))
            for raw, mlp in ((18, encoder.mcs_encoder), (10, encoder.fcs_encoder), (13, encoder.ev_encoder)):
                self.assertEqual(mlp[0].weight.shape, (32, raw))
                self.assertEqual(mlp[3].weight.shape, (32, 32))
            self.assertEqual([tuple(l.linear.weight.shape) for l in encoder.layers], [(104, 32), (64, 104)])
            self.assertEqual(sum(p.numel() for p in encoder.layers.parameters()), 9984)
            self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in net.modules()))
        self.assertEqual(agent.low_actor.mcs_projection.weight.shape, (32, 64))
        self.assertEqual(agent.low_actor.relation_bias[0].weight.shape, (32, 3))
        self.assertEqual(agent.low_critic.relation_encoder[0].weight.shape, (64, 3))
        self.assertEqual(agent.low_critic.candidate_encoder[0].weight.shape, (64, 192))
        self.assertEqual(agent.low_critic.value_head[0].weight.shape, (128, 212))
        own = sum(p.numel() for p in agent.low_actor.parameters()) + sum(p.numel() for p in agent.low_critic.parameters())
        reference = sum(p.numel() for p in xor.low_actor.parameters()) + sum(p.numel() for p in xor.low_critic.parameters())
        self.assertEqual((own, reference, reference - own), (99876, 100388, 512))
        self.assertLess(abs(own - reference) / reference, .01)
        self.assertEqual(agent.aggregation_config, AGGREGATION_CONFIG_32)

    def test_gcn_dense_formula_and_gradients_with_new_width(self):
        states = torch.randn(1, 4, 32, dtype=torch.double, requires_grad=True)
        edges = (torch.zeros(4, dtype=torch.long), torch.tensor([0, 1, 1, 2]), torch.tensor([1, 0, 2, 1]))
        adjacency = NormalizedGCNAdjacency.from_edges(edges, 1, 4, states)
        dense = torch.eye(4, dtype=torch.double)
        dense[edges[1], edges[2]] = 1.
        degree = dense.sum(-1)
        normalized = dense / (degree[:, None] * degree[None, :]).sqrt()
        layer = FreshGCNLayer(32, 104).double()
        sparse = layer(states, adjacency)
        expected = torch.nn.functional.silu((normalized @ states) @ layer.linear.weight.T)
        torch.testing.assert_close(sparse, expected, rtol=1e-12, atol=1e-12)
        left = torch.autograd.grad(sparse.square().sum(), (states, layer.linear.weight), retain_graph=True)
        right = torch.autograd.grad(expected.square().sum(), (states, layer.linear.weight))
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)

    def test_forward_shared_snapshot_ppo_replay_and_nonzero_graph_gradients(self):
        states, candidates, masks, global_state = synthetic_inputs()
        actor, critic = self.agent.low_actor, self.agent.low_critic
        embeddings = actor.graph_encoder(states)
        self.assertEqual([tuple(h.shape) for h in embeddings[1:]],
                         [(2, 10, 64), (2, 5, 64), (2, 300, 64)])
        for index in range(2):
            single = actor.graph_encoder(states[index:index+1])
            for left, right in zip(embeddings[1:], single[1:]):
                torch.testing.assert_close(left[index:index+1], right, rtol=0, atol=0)
        actions = torch.ones(2, dtype=torch.long)
        original = actor.distribution(states, candidates, masks).log_prob(actions)
        lp, entropy, aux, _ = self.agent.evaluate_low_with_auxiliary(states, candidates, masks, actions,
            {'success_targets': torch.ones(2), 'success_mask': torch.ones(2, dtype=torch.bool)},
            {'success_normalizer': 2.})
        torch.testing.assert_close(lp, original, rtol=0, atol=0)
        values = critic(global_state, states, candidates, masks)
        self.assertEqual(values.shape, (2,))
        loss = -lp.mean() - .01 * entropy.mean() + aux + .5 * values.square().mean()
        loss.backward()
        for net in (actor, critic):
            for layer in net.graph_encoder.layers:
                self.assertTrue(torch.isfinite(layer.linear.weight.grad).all())
                self.assertGreater(float(layer.linear.weight.grad.abs().sum()), 0.)

    def test_unsigned_graph_still_ignores_sign_labels_and_has_no_xor_layers(self):
        encoder = self.agent.low_actor.graph_encoder
        states, *_ = synthetic_inputs()
        _, _, _, _, bits = encoder.unpack(states[:1])
        edges = encoder.decode_edges(bits)
        unsigned = encoder.unsigned_edges(edges)
        adjacency = NormalizedGCNAdjacency.from_edges(unsigned, 1, 315, states)
        pairs = set(zip(adjacency.targets.tolist(), adjacency.sources.tolist()))
        self.assertIn((0, 1), pairs)  # negative MCS competition edge retained unsigned
        self.assertIn((0, 15), pairs)  # positive MCS-EV service edge retained unsigned
        self.assertTrue(all((i, i) in pairs for i in range(315)))
        self.assertFalse(any('W_B' in key or 'W_U' in key for key in encoder.state_dict()))

    def test_identical_embeddings_give_bitwise_identical_actor_critic_and_auxiliary(self):
        xor, gcn = V15XorSGCNAgent(20, node_features='optimized'), self.agent
        for name in ('mcs_projection', 'ev_projection', 'relation_bias', 'stay_cost'):
            getattr(gcn.low_actor, name).load_state_dict(getattr(xor.low_actor, name).state_dict())
        with torch.no_grad():
            gcn.low_actor.success_bias.copy_(xor.low_actor.success_bias)
        for name in ('relation_encoder', 'candidate_encoder', 'value_head'):
            getattr(gcn.low_critic, name).load_state_dict(getattr(xor.low_critic, name).state_dict())
        states, candidates, masks, global_state = synthetic_inputs()
        embeddings = (torch.tensor([0, 1]), torch.randn(2, 10, 64), torch.randn(2, 5, 64), torch.randn(2, 300, 64))
        with patch.object(xor.low_actor.graph_encoder, 'forward', return_value=embeddings), \
             patch.object(gcn.low_actor.graph_encoder, 'forward', return_value=embeddings), \
             patch.object(xor.low_critic.graph_encoder, 'forward', return_value=embeddings), \
             patch.object(gcn.low_critic.graph_encoder, 'forward', return_value=embeddings):
            xa, ga = xor.low_actor.components(states, candidates), gcn.low_actor.components(states, candidates)
            for name in xa:
                torch.testing.assert_close(xa[name], ga[name], rtol=0, atol=0)
            torch.testing.assert_close(xor.low_critic(global_state, states, candidates, masks),
                                       gcn.low_critic(global_state, states, candidates, masks), rtol=0, atol=0)
            labels = {'success_targets': torch.ones(2), 'success_mask': torch.ones(2, dtype=torch.bool)}
            arguments = (states, candidates, masks, torch.ones(2, dtype=torch.long), labels, {'success_normalizer': 2.})
            for a, b in zip(xor.evaluate_low_with_auxiliary(*arguments)[:3], gcn.evaluate_low_with_auxiliary(*arguments)[:3]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_profile_checkpoint_roundtrip_old_optimized_narrow_and_guards(self):
        with tempfile.TemporaryDirectory(prefix='gcn-32-checkpoint-') as tmp:
            path = Path(tmp) / 'model.pt'
            for features, profile in (('legacy', 'legacy'), ('optimized', 'legacy'), ('optimized', 'width32')):
                agent = FreshGCNAgent(20, node_features=features, dimension_profile=profile)
                agent.save(path, {'episode': 1})
                if profile == 'legacy':
                    saved = torch.load(path, weights_only=False)
                    saved.pop('dimension_profile')  # absent in historical checkpoints
                    torch.save(saved, path)
                restored, meta = FreshGCNAgent.from_checkpoint(path)
                self.assertEqual((restored.node_features, restored.dimension_profile), (features, profile))
                self.assertEqual(meta['episode'], 1)
                self.assertEqual(restored.aggregation_config, agent.aggregation_config)
                for key, value in agent.low_actor.state_dict().items():
                    torch.testing.assert_close(value, restored.low_actor.state_dict()[key], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'dimension profiles'):
                FreshGCNAgent(20, node_features='optimized', dimension_profile='legacy').load(path)
            with self.assertRaises(ValueError):
                V15XorSGCNAgent.from_checkpoint(path)
            saved = torch.load(path, weights_only=False)
            saved['aggregation_config'] = AGGREGATION_CONFIG
            with self.assertRaises(ValueError):
                FreshGCNAgent._validate_checkpoint(saved)

    def test_cli_config_resume_and_common_training_settings(self):
        args, loss = parse_args([], model_spec=MODEL_SPEC)
        resolve_model_args(args, model_spec=MODEL_SPEC)
        self.assertEqual((args.node_features, args.gcn_dimension_profile), ('optimized', 'width32'))
        self.assertEqual(args.output_dir.name, 'training_results_v15_gcn_features_v2_d32')
        config = training_config(args, loss, self.agent, 0, model_spec=MODEL_SPEC)
        self.assertEqual(config['graph_aggregation_config'], AGGREGATION_CONFIG_32)
        self.assertEqual((config['graph_input_dim'], config['graph_hidden_dim'],
                          config['graph_output_dim'], config['actor_task_dim']), (32, 104, 64, 32))
        self.assertEqual(config['reward_class'], 'reward_v14.V14OutcomeRewardBuilder')
        self.assertFalse(config['graph_training_diagnostics'])
        self.assertTrue(config['share_low_graph_snapshots'])
        with tempfile.TemporaryDirectory(prefix='gcn-32-resume-') as tmp:
            path = Path(tmp) / 'model.pt'
            for features, profile in (('legacy', 'legacy'), ('optimized', 'legacy'), ('optimized', 'width32')):
                FreshGCNAgent(20, node_features=features, dimension_profile=profile).save(path)
                args, _ = parse_args(['--resume', str(path)], model_spec=MODEL_SPEC)
                resolve_model_args(args, model_spec=MODEL_SPEC)
                self.assertEqual((args.node_features, args.gcn_dimension_profile), (features, profile))
            args, _ = parse_args(['--resume', str(path), '--gcn-dimension-profile', 'legacy'], model_spec=MODEL_SPEC)
            with self.assertRaisesRegex(ValueError, 'different GCN dimension profile'):
                resolve_model_args(args, model_spec=MODEL_SPEC)

    def test_shared_entry_passes_profile_into_model_and_saves_correct_metadata(self):
        with tempfile.TemporaryDirectory(prefix='gcn-32-entry-') as tmp:
            with patch('trainer_v15_xorsgcn.collect_episode', side_effect=empty_collection), \
                 patch('trainer_v15_xorsgcn.memory_efficient_ppo_update', return_value={}), \
                 patch('trainer_v15_xorsgcn.plot_curves'):
                main(['--device', 'cpu', '--episodes', '1', '--episodes-per-update', '1', '--output-dir', tmp],
                     model_spec=MODEL_SPEC)
            saved = torch.load(Path(tmp) / 'latest_model.pt', weights_only=False)
            self.assertEqual((saved['graph_input_dim'], saved['graph_hidden_dim'], saved['graph_output_dim']), (32, 104, 64))
            self.assertEqual(saved['metadata']['config']['graph_aggregation_config'], AGGREGATION_CONFIG_32)
            self.assertEqual(saved['metadata']['config']['graph_model'], self.agent.ARCHITECTURE)
            self.assertEqual(saved['dimension_profile'], 'width32')


if __name__ == '__main__':
    unittest.main()
