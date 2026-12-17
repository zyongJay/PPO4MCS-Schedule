"""32-D forward/backward, CLI and checkpoint checks with synthetic graphs only."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agent_v15_xorsgcn import V15XorSGCNAgent
from agent_v15_gcn_fresh import FreshGCNAgent
from global_xor_sgcn_v15 import GlobalXorSGCNEncoder, XorSGCNCritic
from node_features_v15 import OPTIMIZED_LAYOUT, OPTIMIZED_SCHEMA
from trainer_v15_xorsgcn import parse_args, resolve_model_args, training_config
from train_v15_gcn_fresh import MODEL_SPEC as GCN_MODEL_SPEC
from world import World


def synthetic_inputs():
    layout = OPTIMIZED_LAYOUT
    nodes = np.random.default_rng(42).normal(size=layout.node_feature_dim).astype(np.float32)
    bits = np.zeros(layout.edge_bit_count, np.uint8)
    sizes = [layout.mcs_ev_positive_bits, layout.fcs_ev_positive_bits,
             layout.mcs_mcs_negative_bits, layout.mcs_fcs_negative_bits,
             layout.fcs_fcs_negative_bits, layout.ev_ev_negative_bits]
    cursor = 0
    for size in sizes:
        bits[cursor] = 1
        cursor += size
    bits[1] = bits[300] = 1  # shared EV demand for two MCSs
    snapshot = np.concatenate((nodes, np.packbits(bits, bitorder='little').astype(np.float32)))
    states = torch.tensor(np.stack([np.concatenate(([index], snapshot)) for index in (0, 1)]),
                          dtype=torch.float32)
    candidates = torch.zeros(2, 10, 10)
    candidates[..., 6] = -1
    candidates[:, 0, 7] = 1
    candidates[:, 1, 6], candidates[:, 2, 6] = 0, 1
    candidates[:, 1:3, 8:10] = .25
    masks = torch.zeros(2, 10, dtype=torch.bool)
    masks[:, :3] = True
    return states, candidates, masks, torch.zeros(2, 20)


class Width32Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.guard = patch.object(World, '__init__', side_effect=AssertionError('No simulation allowed'))
        self.guard.start()
        self.addCleanup(self.guard.stop)
        torch.manual_seed(42)
        self.agent = V15XorSGCNAgent(20, node_features='optimized')

    def test_default_32_width_all_actor_critic_layers_and_parameter_count(self):
        agent = self.agent
        self.assertEqual((agent.graph_input_dim, agent.graph_hidden_dim,
                          agent.graph_output_dim, agent.task_dim), (32, 32, 64, 32))
        for net in (agent.low_actor, agent.low_critic):
            encoder = net.graph_encoder
            self.assertEqual(encoder.raw_node_dims, (18, 10, 13))
            for mlp, raw in ((encoder.mcs_encoder, 18), (encoder.fcs_encoder, 10), (encoder.ev_encoder, 13)):
                self.assertEqual(mlp[0].weight.shape, (32, raw))
                self.assertEqual(mlp[3].weight.shape, (32, 32))
            for layer, inputs in zip(encoder.layers, (64, 96)):
                self.assertEqual(layer.W_B.weight.shape, (32, inputs))
                self.assertEqual(layer.W_U.weight.shape, (32, inputs))
            self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in net.modules()))
        actor, critic = agent.low_actor, agent.low_critic
        self.assertEqual(actor.mcs_projection.weight.shape, (32, 64))
        self.assertEqual(actor.ev_projection.weight.shape, (32, 64))
        self.assertEqual(actor.relation_bias[0].weight.shape, (32, 3))
        self.assertEqual(critic.relation_encoder[0].weight.shape, (64, 3))
        self.assertEqual(critic.candidate_encoder[0].weight.shape, (64, 192))
        self.assertEqual(critic.value_head[0].weight.shape, (128, 212))
        self.assertEqual(sum(p.numel() for p in actor.parameters()), 19587)
        self.assertEqual(sum(p.numel() for p in critic.parameters()), 80801)
        self.assertTrue(set(map(id, actor.parameters())).isdisjoint(map(id, critic.parameters())))

    def test_synthetic_forward_routes_metric_critic_and_gradients(self):
        states, candidates, masks, global_state = synthetic_inputs()
        actor, critic = self.agent.low_actor, self.agent.low_critic
        b, u = actor.graph_encoder.encode_channels(states)
        self.assertEqual(b.shape, (2, 315, 32))
        self.assertEqual(u.shape, b.shape)
        encoded = actor.graph_encoder(states)
        self.assertEqual([tuple(t.shape) for t in encoded[1:]],
                         [(2, 10, 64), (2, 5, 64), (2, 300, 64)])
        parts = actor.components(states, candidates)
        self.assertEqual(parts['logits'].shape, (2, 10))
        self.assertTrue(((parts['distances'] >= 0) & (parts['distances'] <= 4.000001)).all())
        distribution = actor.distribution(states, candidates, masks)
        self.assertEqual(distribution.probs.shape, (2, 10))
        self.assertTrue((distribution.probs[~masks] == 0).all())
        values = critic(global_state, states, candidates, masks)
        self.assertEqual(values.shape, (2,))
        actions = torch.ones(2, dtype=torch.long)
        logp, entropy, auxiliary, _ = self.agent.evaluate_low_with_auxiliary(
            states, candidates, masks, actions,
            {'success_targets': torch.ones(2), 'success_mask': torch.ones(2, dtype=torch.bool)},
            {'success_normalizer': 2.})
        loss = -logp.mean() - .01 * entropy.mean() + auxiliary + .5 * values.square().mean()
        loss.backward()
        for net in (actor, critic):
            for layer in net.graph_encoder.layers:
                for update in (layer.W_B, layer.W_U):
                    self.assertTrue(torch.isfinite(update.weight.grad).all())
                    self.assertGreater(float(update.weight.grad.abs().sum()), 0.)

    def test_checkpoint_new32_and_old10_load_by_saved_width(self):
        with tempfile.TemporaryDirectory(prefix='xor-width-check-') as tmp:
            path = Path(tmp) / 'model.pt'
            self.agent.save(path, {'episode': 1})
            restored, metadata = V15XorSGCNAgent.from_checkpoint(path)
            self.assertEqual(metadata['episode'], 1)
            self.assertEqual(restored.graph_hidden_dim, 32)
            self.assertEqual(restored.feature_schema, OPTIMIZED_SCHEMA)
            for key, tensor in self.agent.low_actor.state_dict().items():
                torch.testing.assert_close(tensor, restored.low_actor.state_dict()[key], rtol=0, atol=0)
            old = V15XorSGCNAgent(20)
            self.assertEqual(old.graph_hidden_dim, 10)
            old.save(path)
            saved = torch.load(path, weights_only=False)
            # Actual historical checkpoints do not contain these optional fields.
            saved.pop('graph_input_dim')
            saved.pop('task_dim')
            torch.save(saved, path)
            restored, _ = V15XorSGCNAgent.from_checkpoint(path)
            self.assertEqual((restored.graph_hidden_dim, restored.graph_output_dim), (10, 20))
            self.assertEqual(restored.node_features, 'legacy')

    def test_cli_defaults_explicit_width_config_and_new_output_isolation(self):
        args, loss = parse_args([])
        resolve_model_args(args)
        self.assertEqual((args.node_features, args.graph_hidden_dim, args.hidden_dim), ('optimized', 32, 128))
        self.assertEqual(args.output_dir.name, 'training_results_v15_xorsgcn_features_v2_d32')
        config = training_config(args, loss, self.agent, 0)
        self.assertEqual((config['graph_input_dim'], config['graph_hidden_dim'],
                          config['graph_output_dim'], config['actor_task_dim']), (32, 32, 64, 32))
        args, _ = parse_args(['--graph-hidden-dim', '16'])
        resolve_model_args(args)
        self.assertEqual(args.graph_hidden_dim, 16)
        self.assertTrue(args.output_dir.name.endswith('_d16'))
        args, _ = parse_args(['--node-features', 'legacy'])
        resolve_model_args(args)
        self.assertEqual(args.graph_hidden_dim, 10)
        self.assertEqual(args.output_dir.name, 'training_results_v15_xorsgcn')
        with self.assertRaises(ValueError):
            parse_args(['--graph-hidden-dim', '0'])

    def test_resume_preserves_old_or_new_width_and_rejects_width_changes(self):
        with tempfile.TemporaryDirectory(prefix='xor-width-resume-') as tmp:
            path = Path(tmp) / 'model.pt'
            for features, width in (('legacy', 10), ('optimized', 10), ('optimized', 32)):
                agent = V15XorSGCNAgent(20, node_features=features, graph_hidden_dim=width)
                agent.save(path)
                args, _ = parse_args(['--resume', str(path)])
                resolve_model_args(args)
                self.assertEqual((args.node_features, args.graph_hidden_dim), (features, width))
                args, _ = parse_args(['--resume', str(path), '--graph-hidden-dim', str(width + 1)])
                with self.assertRaisesRegex(ValueError, 'different graph_hidden_dim'):
                    resolve_model_args(args)
            narrow = V15XorSGCNAgent(20, node_features='optimized', graph_hidden_dim=10)
            with self.assertRaisesRegex(ValueError, 'graph_hidden_dim'):
                narrow.load(path)

    def test_gcn_control_matches_new_input_output_and_task_dimensions(self):
        args, _ = parse_args([], model_spec=GCN_MODEL_SPEC)
        resolve_model_args(args, model_spec=GCN_MODEL_SPEC)
        self.assertFalse(hasattr(args, 'graph_hidden_dim'))
        self.assertEqual(args.gcn_dimension_profile, 'width32')
        self.assertEqual(args.output_dir.name, 'training_results_v15_gcn_features_v2_d32')
        gcn = FreshGCNAgent(20, node_features='optimized')
        self.assertEqual((gcn.graph_input_dim, gcn.graph_hidden_dim, gcn.graph_output_dim, gcn.task_dim),
                         (32, 104, 64, 32))

    def test_direct_encoder_and_critic_optimized_defaults_are_consistent(self):
        self.assertEqual(GlobalXorSGCNEncoder(node_features='optimized').hidden_dim, 32)
        critic = XorSGCNCritic(20, node_features='optimized')
        self.assertEqual(critic.graph_encoder.output_dim, 64)
        self.assertEqual(critic.value_head[0].in_features, 212)


if __name__ == '__main__':
    unittest.main()
