"""New GCN mathematics, common-head parity, PPO, checkpoint and engine tests."""
from __future__ import annotations

import copy
import csv
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from agent_v15_gcn_fresh import (AGGREGATION_CONFIG, FreshGCNAgent, FreshGCNEncoder,
    FreshGCNLayer, NormalizedGCNAdjacency, NODE_TOTAL)
from agent_v15_xorsgcn import V15XorSGCNAgent
from collect_v15_xorsgcn import XorSGCNEnv, collect_episode
from config import MCS_CRITIC_STATE_DIM, MCS_HIGH_FEAT_DIM
from global_signed_graph_v15 import DIRECTED_RELATIONS
from memory_efficient_ppo_v16 import memory_efficient_ppo_update
from observation_v15 import MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT
from plot_v15_xorsgcn import CURVE_PANELS, TRAINING_LOG_SCHEMA_VERSION
from train_v15_gcn_fresh import DEFAULT_OUTPUT_DIR, MODEL_SPEC, main
from trainer_v15_xorsgcn import parse_args, training_config


class GCNChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.global_dim = MCS_CRITIC_STATE_DIM - MCS_HIGH_FEAT_DIM
        cls.agent = FreshGCNAgent(cls.global_dim, hidden_dim=32)
        cls.args, _ = parse_args(['--seed', '3000', '--max-steps', '12'], model_spec=MODEL_SPEC)
        cls.env = XorSGCNEnv(3000)
        cls.obs = list(cls.env.reset().values())
        cls.states = torch.tensor(np.stack([o['low_self_state'] for o in cls.obs]))
        cls.candidates = torch.tensor(np.stack([o['low_candidates'] for o in cls.obs]))
        cls.masks = torch.tensor(np.stack([o['low_candidate_mask'] for o in cls.obs]))
        cls.global_states = torch.tensor(np.stack([cls.env.world.obs_builder.global_state()] * len(cls.obs)))
        cls.row, cls.high, cls.low = collect_episode(copy.deepcopy(cls.agent), cls.args, 1)

    def test_sparse_operator_dense_formula_duplicates_selfloops_and_gradients(self):
        # Two separate graphs with heterogeneous degrees and an isolated node.
        triples = [(b, i, j) for b, pairs in enumerate(([(0, 1), (1, 0), (1, 2), (2, 1)],
                    [(0, 2), (2, 0)])) for i, j in pairs]
        triples += [triples[0], (0, 1, 1)]  # duplicate and supplied self-loop
        edges = tuple(torch.tensor([e[k] for e in triples]) for k in range(3))
        states = torch.randn(2, 4, 3, dtype=torch.double, requires_grad=True)
        adjacency = NormalizedGCNAdjacency.from_edges(edges, 2, 4, states)
        dense = torch.eye(4, dtype=torch.double).repeat(2, 1, 1)
        for b, i, j in triples:
            dense[b, i, j] = 1
        degree = dense.sum(-1)
        normalized = dense / (degree.unsqueeze(-1) * degree.unsqueeze(-2)).sqrt()
        layer = FreshGCNLayer(3, 5).double()
        actual = layer(states, adjacency)
        expected = torch.nn.functional.silu((normalized @ states) @ layer.linear.weight.T)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        ga = torch.autograd.grad(actual.square().sum(), (states, layer.linear.weight), retain_graph=True)
        gb = torch.autograd.grad(expected.square().sum(), (states, layer.linear.weight))
        for a, b in zip(ga, gb):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        self.assertEqual(len(adjacency.targets), 14)  # 8 loops + 6 unique nonloops

    def test_codec_union_preserves_every_edge_ignores_sign_and_is_symmetric(self):
        encoder = self.agent.low_actor.graph_encoder
        _, *_nodes, packed = encoder.unpack(self.states[:1])
        edges = encoder.decode_edges(packed)
        first = encoder.unsigned_edges(edges)
        swapped = {key: ('negative' if sign == 'positive' else 'positive', target, source)
                   for key, (sign, target, source) in DIRECTED_RELATIONS.items()}
        with patch('agent_v15_gcn_fresh.DIRECTED_RELATIONS', swapped):
            second = encoder.unsigned_edges(edges)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        pairs = {(int(b), int(i), int(j)) for b, i, j in zip(*first)}
        self.assertEqual(len(pairs), sum(len(e[0]) for e in edges.values()))
        self.assertTrue(all((b, j, i) in pairs for b, i, j in pairs))
        adjacency = NormalizedGCNAdjacency.from_edges(first, 1, NODE_TOTAL, self.states)
        self.assertEqual(len(adjacency.targets), len(pairs) + NODE_TOTAL)

    def test_dimensions_parameter_budget_no_unwanted_modules_or_shared_actor_critic(self):
        agent = self.agent
        self.assertEqual([tuple(l.linear.weight.shape) for l in agent.low_actor.graph_encoder.layers],
                         [(32, 10), (20, 32)])
        xor = V15XorSGCNAgent(self.global_dim, hidden_dim=32)
        self.assertEqual(sum(p.numel() for p in agent.low_actor.graph_encoder.layers.parameters()), 960)
        self.assertEqual(sum(p.numel() for p in xor.low_actor.graph_encoder.layers.parameters()), 1000)
        self.assertEqual(sum(p.numel() for p in xor.low_actor.parameters())
                         - sum(p.numel() for p in agent.low_actor.parameters()), 40)
        self.assertEqual(sum(p.numel() for p in xor.low_critic.parameters())
                         - sum(p.numel() for p in agent.low_critic.parameters()), 40)
        self.assertFalse(any(isinstance(m, nn.Dropout) for m in agent.low_actor.modules()))
        self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in agent.low_actor.graph_encoder.layers.modules()))
        self.assertFalse(any('W_B' in n or 'W_U' in n or 'attention' in n or 'ffn' in n
                             for n, _ in agent.low_actor.named_parameters()))
        a = {p.data_ptr() for p in agent.low_actor.parameters()}
        b = {p.data_ptr() for p in agent.low_critic.parameters()}
        self.assertFalse(a & b)

    def test_shared_and_different_graph_batches_match_individual_forward(self):
        encoder = self.agent.low_actor.graph_encoder
        with patch.object(encoder, 'decode_edges', wraps=encoder.decode_edges) as decode:
            result = encoder(self.states)
            self.assertEqual(decode.call_args.args[0].shape[0], 1)
        self.assertEqual(result[1].shape, (len(self.obs), MCS_NODE_COUNT, 20))
        other = XorSGCNEnv(3001)
        obs = list(other.reset().values())[0]
        states = torch.stack((self.states[0], torch.tensor(obs['low_self_state'])))
        batched = encoder(states)
        for row in range(2):
            single = encoder(states[row])
            for a, b in zip(batched, single):
                torch.testing.assert_close(a[row:row + 1], b, rtol=2e-5, atol=2e-7)

    def test_actor_decoder_and_critic_readout_match_xor_with_identical_embeddings(self):
        fresh = copy.deepcopy(self.agent)
        xor = V15XorSGCNAgent(self.global_dim, hidden_dim=32)
        # Share a frozen stub solely to prove downstream code equality.
        class Stub(nn.Module):
            def forward(self, states):
                b = states.shape[0]
                return states[:, 0].long(), em[:b], ef[:b], ee[:b]
        b = len(self.obs)
        em, ef, ee = (torch.randn(b, n, 20) for n in (MCS_NODE_COUNT, FCS_NODE_COUNT, EV_NODE_COUNT))
        for name in ('low_actor', 'low_critic'):
            target, source = getattr(fresh, name), getattr(xor, name)
            state = {k: v for k, v in source.state_dict().items() if not k.startswith('graph_encoder.')}
            target.load_state_dict(state, strict=False)
            target.graph_encoder = Stub()
            source.graph_encoder = Stub()
        pa = fresh.low_actor.components(self.states, self.candidates)
        pb = xor.low_actor.components(self.states, self.candidates)
        for key in pa:
            torch.testing.assert_close(pa[key], pb[key], rtol=0, atol=0)
        va = fresh.low_values(self.global_states, self.states, self.candidates, self.masks)
        vb = xor.low_values(self.global_states, self.states, self.candidates, self.masks)
        torch.testing.assert_close(va, vb, rtol=0, atol=0)
        actions = torch.zeros(b, dtype=torch.long)
        labels = {'success_targets': torch.rand(b), 'success_mask': torch.ones(b, dtype=torch.bool)}
        ra = fresh.evaluate_low_with_auxiliary(self.states, self.candidates, self.masks, actions, labels,
                                             {'success_normalizer': float(b)})
        rb = xor.evaluate_low_with_auxiliary(self.states, self.candidates, self.masks, actions, labels,
                                           {'success_normalizer': float(b)})
        for a, b in zip(ra[:3], rb[:3]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_real_ppo_replay_auxiliary_gradients_and_optimizer_steps(self):
        agent = copy.deepcopy(self.agent)
        before_a = [p.detach().clone() for p in agent.low_actor.graph_encoder.parameters()]
        before_c = [p.detach().clone() for p in agent.low_critic.graph_encoder.parameters()]
        metrics = memory_efficient_ppo_update(agent, self.high, self.low, 1, 1, 64, .2, 0., .01, .5,
            train_high=False, low_microbatch_size=7, compact_rollout=True, sample_weighted_metrics=True)
        self.assertLess(metrics['low_preupdate_logprob_max_abs_error'], 2e-6)
        self.assertEqual(metrics['low_rank_loss'], 0)
        self.assertTrue(np.isfinite(metrics['low_actor_total_loss']))
        for before, net in ((before_a, agent.low_actor.graph_encoder), (before_c, agent.low_critic.graph_encoder)):
            self.assertTrue(any(not torch.equal(a, p) for a, p in zip(before, net.parameters())))
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()))
        # Lsuccess alone must also reach the GCN, not just a disconnected head.
        agent.low_optimizer.zero_grad(set_to_none=True)
        labels = {'success_targets': torch.ones(len(self.obs)), 'success_mask': torch.ones(len(self.obs), dtype=torch.bool)}
        # Choose a real EV if available; Stay still reads the own embedding.
        actions = self.masks.long().sum(-1).sub(1)
        _lp, _ent, loss, _stats = agent.evaluate_low_with_auxiliary(self.states, self.candidates,
            self.masks, actions, labels, {'success_normalizer': float(len(self.obs))})
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in agent.low_actor.graph_encoder.parameters()
                               if p.grad is not None), 0)

    def test_checkpoint_roundtrip_optimizers_architecture_and_loss_guards(self):
        agent = copy.deepcopy(self.agent)
        memory_efficient_ppo_update(agent, self.high, self.low, 1, 1, 64, .2, 0., .01, .5,
            train_high=False, low_microbatch_size=16, compact_rollout=True, compute_preupdate_diagnostics=False)
        with tempfile.TemporaryDirectory(prefix='fresh-gcn-checkpoint-') as tmp:
            path = Path(tmp) / 'model.pt'
            agent.save(path, {'episode': 8})
            restored, metadata = FreshGCNAgent.from_checkpoint(path, load_optimizers=True)
            self.assertEqual(metadata['episode'], 8)
            self.assertTrue(restored.low_optimizer.state)
            for a, b in zip(agent.low_actor.parameters(), restored.low_actor.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                V15XorSGCNAgent.from_checkpoint(path)
            saved = torch.load(path, weights_only=False)
            saved['architecture'] = 'v15_homogeneous_gcn_unsigned_low_mappo'
            with self.assertRaises(ValueError):
                FreshGCNAgent._validate_checkpoint(saved)

    def test_same_defaults_config_reports_and_no_old_gcn_imports(self):
        xa, xl = parse_args([])
        ga, gl = parse_args([], model_spec=MODEL_SPEC)
        self.assertEqual({k: v for k, v in vars(xa).items() if k not in ('output_dir', 'graph_hidden_dim')},
                         {k: v for k, v in vars(ga).items() if k not in ('output_dir', 'gcn_dimension_profile')})
        self.assertEqual(xl, gl)
        self.assertEqual(ga.output_dir, DEFAULT_OUTPUT_DIR)
        c = training_config(ga, gl, self.agent, 0, model_spec=MODEL_SPEC)
        self.assertEqual(c['graph_aggregation_config'], AGGREGATION_CONFIG)
        self.assertEqual(c['graph_hidden_dim'], 32)
        self.assertEqual(c['graph_input_dim'], 10)
        self.assertEqual(c['graph_output_dim'], 20)
        self.assertEqual(c['actor_task_dim'], 10)
        self.assertEqual(c['curve_panels'], [p[0] for p in CURVE_PANELS])
        result = subprocess.run([sys.executable, '-c',
            "import train_v15_gcn_fresh,sys; assert not any(k in sys.modules for k in "
            "('global_gcn_v15','train_v15_gcn','train_v15_gcn_outcome_reward')); print('clean imports')"],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_fixed_scenario_evaluation_entry(self):
        from test_v15_gcn_fresh import evaluate
        from train_v15_outcome_reward import V15OutcomeRewardEnv
        agent = copy.deepcopy(self.agent)
        row = evaluate(agent, Path('test-only.pt'), {'episode': 1}, 3000, 5)
        self.assertEqual(row['policy_name'], 'v15-gcn-fresh')
        self.assertEqual(row['policy_type'], agent.ARCHITECTURE)
        self.assertEqual(row['scenario_seed'], 3000)
        self.assertTrue(0 <= row['ev_charge_success_ratio'] <= 1)
        self.assertTrue(agent.deterministic_low_actions)
        self.assertNotIn(3000, V15OutcomeRewardEnv.instances)

    def test_real_short_training_resume_and_six_panel_output(self):
        with tempfile.TemporaryDirectory(prefix='fresh-gcn-train-') as tmp:
            options = ['--device', 'cpu', '--seed', '3000', '--max-steps', '8', '--episodes-per-update', '2',
                '--update-epochs', '1', '--hidden-dim', '32', '--low-minibatch-size', '64',
                '--low-microbatch-size', '7', '--output-dir', tmp]
            main([*options, '--episodes', '2'])
            self.assertGreater((Path(tmp) / 'convergence_curves.png').stat().st_size, 1000)
            main([*options, '--episodes', '1', '--resume', str(Path(tmp) / 'latest_model.pt')])
            with (Path(tmp) / 'training_log.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(r['episode']) for r in rows], [1, 2, 3])
            self.assertTrue(all(r['training_log_schema_version'] == TRAINING_LOG_SCHEMA_VERSION for r in rows))
            self.assertFalse(any(k.startswith('high_actor') or k.startswith('high_critic') for k in rows[0]))
            for field, *_ in CURVE_PANELS:
                self.assertIn(field, rows[0])
            c = json.loads((Path(tmp) / 'training_config.json').read_text())
            checkpoint = torch.load(Path(tmp) / 'latest_model.pt', weights_only=False)
            self.assertEqual(c, checkpoint['metadata']['config'])
            self.assertEqual(c['experiment_version'], 'v15-gcn-fresh')
            self.assertEqual(c['reward_class'], 'reward_v14.V14OutcomeRewardBuilder')
            self.assertEqual(c['auxiliary_loss_config'], asdict(self.agent.loss_config))
            with self.assertRaises(ValueError):
                main([*options, '--episodes', '1'])


if __name__ == '__main__':
    unittest.main()
