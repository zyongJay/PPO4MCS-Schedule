"""CPU checks for complete XOR routing, metric decoding and PPO auxiliaries."""
from __future__ import annotations

import copy
import itertools
from dataclasses import replace
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import train as base_train
from agent_v15_xorsgcn import V15XorSGCNAgent
from config import MCS_CRITIC_STATE_DIM, MCS_HIGH_FEAT_DIM
from global_xor_sgcn_v15 import (
    AGGREGATION_CONFIG, GlobalXorSGCNEncoder, NODE_TOTAL,
    SparseMeanNeighborhood, XorSGCNLayer,
)
from loss_v15_xorsgcn import XorLossConfig, XorSGCNLoss, rank_loss, success_loss
from memory_efficient_ppo_v16 import memory_efficient_ppo_update
from reward_v14 import V14OutcomeRewardBuilder
from rollout_v15_xorsgcn import (
    SuccessEvent, SuccessTarget, XorSGCNRolloutBuffer, build_success_targets,
)
from train_v15_xorsgcn import XorSGCNEnv, collect_episode, main as train_main
from v15_signed_graph import V15SignedGraphMAPPOAgent


class RoutingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def _neighborhoods(self, signs, states):
        edges = []
        for sign in (1, -1):
            positions = [index for index, value in enumerate(signs) if value == sign]
            target = torch.tensor(positions, dtype=torch.long)
            edge = (torch.zeros_like(target), target, target + 1)
            edges.append(SparseMeanNeighborhood.from_edges(edge, 1, len(signs) + 1, states))
        return edges

    def test_all_symbol_combinations_route_by_positive_edge_parity(self):
        # Remove self blocks and nonlinearities to isolate every path signal.
        # Includes all four two-hop routes and their multi-hop composition.
        for length in range(1, 5):
            for signs in itertools.product((1, -1), repeat=length):
                with self.subTest(signs=signs):
                    initial = torch.zeros(1, length + 1, 1)
                    initial[0, -1, 0] = 3
                    positive, negative = self._neighborhoods(signs, initial)
                    b, u = initial, None
                    for index in range(length):
                        layer = XorSGCNLayer(1, first_layer=index == 0)
                        layer.activation = torch.nn.Identity()
                        with torch.no_grad():
                            for weight in (layer.W_B.weight, layer.W_U.weight):
                                weight.zero_()
                                weight[:, :-1] = 1
                        b, u = layer(b, u, positive, negative)
                    expected_b = 3. if signs.count(1) % 2 else 0.
                    self.assertEqual(float(b[0, 0, 0].detach()), expected_b)
                    self.assertEqual(float(u[0, 0, 0].detach()), 3. - expected_b)

    def test_sign_group_means_empty_neighbors_and_batch_isolation(self):
        states = torch.tensor([[[1.], [2.], [4.]], [[10.], [20.], [40.]]])
        edge = (torch.tensor([0, 0, 1]), torch.tensor([0, 0, 0]), torch.tensor([1, 2, 1]))
        plan = SparseMeanNeighborhood.from_edges(edge, 2, 3, states)
        expected = torch.tensor([[[3.], [0.], [0.]], [[20.], [0.], [0.]]])
        torch.testing.assert_close(plan.mean(states), expected, rtol=0, atol=0)
        empty = tuple(torch.empty(0, dtype=torch.long) for _ in range(3))
        isolated = SparseMeanNeighborhood.from_edges(empty, 2, 3, states)
        torch.testing.assert_close(isolated.mean(states), torch.zeros_like(states))
        layer = XorSGCNLayer(1, first_layer=True)
        layer.activation = torch.nn.Identity()
        with torch.no_grad():
            layer.W_B.weight.copy_(torch.tensor([[0., 2.]]))
            layer.W_U.weight.copy_(torch.tensor([[0., 3.]]))
        b, u = layer(states, None, isolated, isolated)
        torch.testing.assert_close(b, states * 2)
        torch.testing.assert_close(u, states * 3)

    def test_only_independent_WB_WU_no_relation_maps_attention_or_fusion(self):
        encoder = GlobalXorSGCNEncoder(hidden_dim=7)
        self.assertEqual(encoder.output_dim, 14)
        self.assertEqual({name for name, _ in encoder.layers.named_parameters()},
                         {'0.W_B.weight', '0.W_U.weight', '1.W_B.weight', '1.W_U.weight'})
        self.assertEqual(encoder.layers[0].W_B.weight.shape, (7, 14))
        self.assertEqual(encoder.layers[1].W_U.weight.shape, (7, 21))
        self.assertIsNot(encoder.layers[0].W_B.weight, encoder.layers[0].W_U.weight)
        for forbidden in ('queries', 'keys', 'values', 'gates', 'message_updates'):
            self.assertFalse(any(forbidden in name for name, _ in encoder.named_parameters()))
        with self.assertRaises(ValueError):
            GlobalXorSGCNEncoder(layers=1)


class LossChecks(unittest.TestCase):
    def test_success_mask_targets_and_gradient_direction(self):
        logits = torch.zeros(3, requires_grad=True)
        targets = torch.tensor([1., 0., float('nan')], requires_grad=True)
        loss = success_loss(logits, targets, torch.tensor([True, True, False]))
        self.assertAlmostEqual(loss.item(), .25)
        loss.backward()
        self.assertLess(logits.grad[0], 0)
        self.assertGreater(logits.grad[1], 0)
        self.assertEqual(logits.grad[2], 0)
        self.assertIsNone(targets.grad)
        self.assertEqual(success_loss(logits, targets, torch.zeros(3).bool()).item(), 0)

    def test_success_accumulation_uses_logical_valid_denominator(self):
        logits = torch.tensor([.3, -.6, .7, 1.], requires_grad=True)
        y = torch.tensor([1., 0., .4, .9])
        mask = torch.tensor([True, False, True, True])
        full = success_loss(logits, y, mask)
        grad_full, = torch.autograd.grad(full, logits)
        split = sum(success_loss(logits[s], y[s], mask[s], normalizer=3)
                    for s in (slice(0, 2), slice(2, 4)))
        grad_split, = torch.autograd.grad(split, logits)
        torch.testing.assert_close(full, split)
        torch.testing.assert_close(grad_full, grad_split)

    def test_rank_margin_weight_and_disabled_behavior(self):
        distances = torch.tensor([[2., 1., 4.]], requires_grad=True)
        pairs = torch.tensor([[0, 0, 1], [0, 0, 2]])
        loss = rank_loss(distances, pairs, margin=.2, weights=torch.tensor([2., 1.]))
        self.assertAlmostEqual(loss.item(), .8, places=6)
        loss.backward()
        self.assertGreater(distances.grad[0, 0], 0)
        self.assertLess(distances.grad[0, 1], 0)
        self.assertEqual(distances.grad[0, 2], 0)
        with self.assertRaises(ValueError):
            rank_loss(distances, pairs, legal_mask=torch.tensor([[True, False, True]]))
        with self.assertRaises(ValueError):
            rank_loss(distances, torch.tensor([[0, 1, 1]]))
        zero = torch.zeros(1, requires_grad=True)
        args = (zero, torch.ones(1), torch.ones(1).bool(), distances)
        _total, metrics = XorSGCNLoss()(*args)
        self.assertEqual(metrics['low_rank_loss'].item(), 0)
        with self.assertRaises(ValueError):
            XorSGCNLoss(XorLossConfig(rank_weight=.1))(*args)
        total, metrics = XorSGCNLoss(XorLossConfig(rank_weight=.1))(*args, pairs=pairs)
        self.assertGreater(total.item(), 0)
        self.assertGreater(metrics['low_rank_loss'].item(), 0)

    def test_invalid_config_and_labels_rejected(self):
        for kwargs in ({'temperature': 0}, {'success_gamma': 1.1},
                       {'rank_weight': -1}, {'success_weight': float('nan')}):
            with self.assertRaises(ValueError):
                XorLossConfig(**kwargs)
        with self.assertRaises(ValueError):
            success_loss(torch.zeros(1), torch.tensor([1.2]))

    def test_training_rejects_rank_without_labels_before_creating_results(self):
        with tempfile.TemporaryDirectory(prefix='v15-xorsgcn-rank-check-') as temp:
            output = Path(temp) / 'not-created'
            with self.assertRaisesRegex(ValueError, 'no rank labels collected'):
                train_main(['--rank-weight', '.1', '--output-dir', str(output)])
            self.assertFalse(output.exists())


def transition(decision, serve=1, mcs=0, terminal=False, truncated=False):
    return SimpleNamespace(decision_id=decision, serve_option_id=serve,
                           mcs_id=mcs, terminal=terminal, truncated=truncated)


class SuccessTargetChecks(unittest.TestCase):
    def test_delayed_credit_same_serve_only_and_not_ev_id_matching(self):
        transitions = [transition(1), transition(2, terminal=True),
                       transition(3, serve=2, terminal=True),
                       transition(4, mcs=1, terminal=True)]
        # EV ID deliberately unrelated to any candidate/decision IDs.
        result = build_success_targets(transitions, {1: 0, 2: 3, 3: 6, 4: 0},
                                       [SuccessEvent(2, 5, 299, .8)], gamma=.5)
        self.assertAlmostEqual(result[1].value, .8 * .5 ** 5)
        self.assertAlmostEqual(result[2].value, .8 * .5 ** 2)
        self.assertEqual(result[3], SuccessTarget(0, True))
        self.assertEqual(result[4], SuccessTarget(0, True))

    def test_censored_whole_group_unknown_unless_success_observed(self):
        transitions = [transition(1), transition(2, truncated=True)]
        unknown = build_success_targets(transitions, {1: 0, 2: 2}, [])
        self.assertTrue(all(not value.observed for value in unknown.values()))
        known = build_success_targets(transitions, {1: 0, 2: 2}, [SuccessEvent(2, 3, 70, 1)])
        self.assertTrue(all(value.observed for value in known.values()))

    def test_invalid_event_attribution_rejected_and_initial_success_ignored(self):
        transitions = [transition(1, terminal=True)]
        self.assertEqual(build_success_targets(transitions, {1: 0},
                         [SuccessEvent(-1, 0, 1, 1)])[1], SuccessTarget(0, True))
        for events in ([SuccessEvent(2, 1, 0, 1)],
                       [SuccessEvent(1, -1, 0, 1)],
                       [SuccessEvent(1, 1, 0, 1), SuccessEvent(1, 2, 0, 1)]):
            with self.assertRaises(ValueError):
                build_success_targets(transitions, {1: 0}, events)


class IntegrationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.agent = V15XorSGCNAgent(MCS_CRITIC_STATE_DIM - MCS_HIGH_FEAT_DIM,
                                    hidden_dim=32)
        cls.agent.train()
        with patch.object(sys, 'argv', ['train', '--seed', '3000', '--max-steps', '12',
                                       '--fixed-high-threshold']):
            args = base_train.parse_args()
        args.share_low_graph_snapshots = True
        args.low_self_state_shared_prefix_dim = 1
        cls.row, cls.high, cls.low = collect_episode(cls.agent, args, 1)
        cls.data = cls.low.as_tensors('cpu')

    def test_sparse_encoder_matches_dense_formula_and_shared_graph_gradients(self):
        encoder = copy.deepcopy(self.agent.low_actor.graph_encoder)
        states = self.data['low_self_states'][:6].clone()
        # Also force the shared-graph path with different current-MCS slots.
        states[1:, 1:] = states[0, 1:]
        states[:, 0] = torch.arange(states.shape[0])
        _, mcs, fcs, ev, bits = encoder.unpack(states)
        h = torch.cat((encoder.mcs_encoder(mcs), encoder.fcs_encoder(fcs),
                       encoder.ev_encoder(ev)), dim=1)
        merged = encoder.merge_signed_edges(encoder.decode_edges(bits))
        means = {}
        for sign, (batch, target, source) in merged.items():
            adjacency = h.new_zeros(states.shape[0], NODE_TOTAL, NODE_TOTAL)
            adjacency[batch, target, source] = 1
            means[sign] = adjacency / adjacency.sum(-1, keepdim=True).clamp_min(1)
        first, second = encoder.layers
        b1 = torch.nn.functional.silu(first.W_B(torch.cat((means['positive'] @ h, h), -1)))
        u1 = torch.nn.functional.silu(first.W_U(torch.cat((means['negative'] @ h, h), -1)))
        b2 = torch.nn.functional.silu(second.W_B(torch.cat(
            (means['positive'] @ u1, means['negative'] @ b1, b1), -1)))
        u2 = torch.nn.functional.silu(second.W_U(torch.cat(
            (means['positive'] @ b1, means['negative'] @ u1, u1), -1)))
        expected = torch.cat((b2, u2), -1)
        _current, actual_mcs, actual_fcs, actual_ev = encoder(states)
        actual = torch.cat((actual_mcs, actual_fcs, actual_ev), dim=1)
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-5)
        sparse_grad = torch.autograd.grad(actual.square().sum(), tuple(encoder.parameters()))
        dense_grad = torch.autograd.grad(expected.square().sum(), tuple(encoder.parameters()))
        for a, b in zip(sparse_grad, dense_grad):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=2e-4)

    def test_both_networks_use_separate_xor_encoders_and_read_both_channels(self):
        agent = self.agent
        self.assertIsInstance(agent.low_actor.graph_encoder, GlobalXorSGCNEncoder)
        self.assertIsInstance(agent.low_critic.graph_encoder, GlobalXorSGCNEncoder)
        self.assertFalse({id(p) for p in agent.low_actor.parameters()} &
                         {id(p) for p in agent.low_critic.parameters()})
        self.assertEqual(agent.low_actor.mcs_projection.in_features, 2 * agent.graph_hidden_dim)
        self.assertEqual(agent.low_actor.ev_projection.in_features, 2 * agent.graph_hidden_dim)
        d = self.data
        values = agent.low_values(d['global_states'][:3], d['low_self_states'][:3],
                                  d['low_candidates'][:3], d['low_masks'][:3])
        self.assertEqual(values.shape, (3,))
        self.assertTrue(torch.isfinite(values).all())

    def test_mixed_graph_batch_matches_individual_graphs_and_empty_edges(self):
        encoder = self.agent.low_actor.graph_encoder
        states = self.data['low_self_states'][:3].clone()
        states[1, 2] += .25  # Different first MCS feature, same topology.
        from observation_v15 import V15_LAYOUT
        states[2, 1 + V15_LAYOUT.node_feature_dim:] = 0  # Isolated-node graph.
        batched = encoder(states)
        for row in range(states.shape[0]):
            individual = encoder(states[row])
            for a, b in zip(batched, individual):
                torch.testing.assert_close(a[row:row + 1], b, atol=2e-7, rtol=2e-5)

    def test_fixed_scenario_evaluation_entry(self):
        from test_v15_xorsgcn import evaluate
        agent = copy.deepcopy(self.agent)
        row = evaluate(agent, Path('unused-test-checkpoint.pt'), {'episode': 1}, 1050, 5)
        self.assertEqual(row['policy_type'], agent.ARCHITECTURE)
        self.assertTrue(0 <= row['ev_charge_success_ratio'] <= 1)
        self.assertTrue(agent.deterministic_low_actions)
        self.assertEqual(agent.attention_heads, 0)

    def test_real_rollout_annotations_shared_storage_and_buffer_merge(self):
        self.assertGreater(len(self.low), 0)
        self.assertEqual(len(self.low.success_targets), len(self.low))
        self.assertEqual(len(self.low._shared_state_suffixes),
                         len({t.shared_state_id for t in self.low.transitions}))
        merged = XorSGCNRolloutBuffer(share_low_graph_snapshots=True,
                                      low_self_state_shared_prefix_dim=1)
        merged.extend_completed(self.low)
        merged_data = merged.as_tensors('cpu')
        for key in self.data:
            torch.testing.assert_close(self.data[key], merged_data[key])
        with self.assertRaises(ValueError):
            merged.extend_completed(self.low)
        self.assertFalse(hasattr(XorSGCNEnv, 'instances'))

    def test_distance_policy_stay_and_success_loss_reaches_encoder(self):
        agent = copy.deepcopy(self.agent)
        d = self.data
        states, candidates, masks = (d[key][:8] for key in (
            'low_self_states', 'low_candidates', 'low_masks'))
        parts = agent.low_actor.components(states, candidates)
        relation = candidates[..., 7:10]
        torch.testing.assert_close(parts['logits'], -parts['distances'] /
            agent.loss_config.temperature + agent.low_actor.relation_bias(relation).squeeze(-1))
        self.assertTrue((parts['distances'] >= -1e-6).all())
        self.assertTrue((parts['distances'] <= 4.00001).all())
        distribution = agent.low_actor.distribution(states, candidates, masks)
        self.assertTrue((distribution.probs[~masks] == 0).all())
        # Stay has no pseudo-EV dependence, even if its unused EV index changes.
        changed = candidates.clone()
        changed[..., 6] = torch.where(changed[..., 7] > .5,
                                      torch.tensor(299.), changed[..., 6])
        torch.testing.assert_close(parts['logits'], agent.low_actor.logits(states, changed))
        valid_ev = masks & (candidates[..., 7] < .5)
        if not valid_ev.any():
            self.fail('test scenario must contain real EV candidate actions')
        loss = success_loss(parts['success_logits'][valid_ev],
                            torch.ones_like(parts['success_logits'][valid_ev]))
        agent.low_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for module in (agent.low_actor.graph_encoder, agent.low_actor.mcs_projection,
                       agent.low_actor.ev_projection):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()
                                   if p.grad is not None), 0)
        for layer in agent.low_actor.graph_encoder.layers:
            for weight in (layer.W_B.weight, layer.W_U.weight):
                self.assertGreater(float(weight.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in agent.low_critic.parameters()))
        self.assertFalse(any(name.startswith('scorer.') for name, _ in agent.low_actor.named_parameters()))

    def test_auxiliary_full_and_microbatch_gradients_match_with_uneven_masks(self):
        agent = copy.deepcopy(self.agent)
        d = self.data
        n = min(9, len(self.low))
        indices = torch.arange(n)
        aux = {'success_targets': torch.linspace(.1, .9, n),
               'success_mask': torch.arange(n) % 3 == 0}
        normalizers = {'success_normalizer': float(aux['success_mask'].sum())}

        def backward(chunks):
            agent.low_optimizer.zero_grad(set_to_none=True)
            for ix in chunks:
                _lp, _entropy, loss, _metrics = agent.evaluate_low_with_auxiliary(
                    d['low_self_states'][ix], d['low_candidates'][ix], d['low_masks'][ix],
                    d['low_actions'][ix], {key: value[ix] for key, value in aux.items()}, normalizers)
                loss.backward()
            return {name: p.grad.clone() for name, p in agent.low_actor.named_parameters()
                    if p.grad is not None}

        full, split = backward([indices]), backward(indices.split(2))
        self.assertEqual(set(full), set(split))
        for name in full:
            torch.testing.assert_close(full[name], split[name], atol=2e-7, rtol=2e-5, msg=name)

    def test_accelerated_ppo_and_checkpoint_roundtrip(self):
        agent = copy.deepcopy(self.agent)
        metrics = memory_efficient_ppo_update(agent, self.high, self.low,
                    1, 64, 64, .2, .01, .01, .5, train_high=False,
                    low_microbatch_size=8, diagnostic_chunk_size=7)
        self.assertLess(metrics['low_preupdate_logprob_max_abs_error'], 2e-6)
        self.assertGreater(metrics['low_success_loss'], 0)
        self.assertEqual(metrics['low_rank_loss'], 0)
        self.assertAlmostEqual(metrics['low_auxiliary_loss'],
                               metrics['low_success_loss'] * .1, places=7)
        self.assertTrue(agent.low_optimizer.state)
        with tempfile.TemporaryDirectory(prefix='v15-xorsgcn-test-') as temp:
            checkpoint = Path(temp) / 'model.pt'
            agent.save(checkpoint, {'episode': 1})
            loaded, metadata = V15XorSGCNAgent.from_checkpoint(checkpoint, load_optimizers=True)
            self.assertEqual(metadata['episode'], 1)
            self.assertEqual(loaded.loss_config, agent.loss_config)
            self.assertTrue(loaded.low_optimizer.state)
            loaded.eval()
            agent.eval()
            torch.testing.assert_close(loaded.low_actor.logits(self.data['low_self_states'][:2],
                        self.data['low_candidates'][:2]),
                        agent.low_actor.logits(self.data['low_self_states'][:2],
                        self.data['low_candidates'][:2]), rtol=0, atol=0)
            mismatch = V15XorSGCNAgent(MCS_CRITIC_STATE_DIM - MCS_HIGH_FEAT_DIM,
                hidden_dim=32, loss_config=replace(agent.loss_config, temperature=.8))
            with self.assertRaises(ValueError):
                mismatch.load(checkpoint)
            with self.assertRaises(ValueError):
                V15SignedGraphMAPPOAgent.from_checkpoint(checkpoint)
            custom_config = replace(agent.loss_config, temperature=.8,
                                    success_weight=.23, success_gamma=.97)
            custom = V15XorSGCNAgent(MCS_CRITIC_STATE_DIM - MCS_HIGH_FEAT_DIM,
                                     hidden_dim=32, loss_config=custom_config)
            custom.save(checkpoint)
            reloaded, _ = V15XorSGCNAgent.from_checkpoint(checkpoint)
            self.assertEqual(reloaded.loss_config, custom_config)
            self.assertEqual(reloaded.low_actor.loss_config, custom_config)
            saved = torch.load(checkpoint, weights_only=False)
            self.assertEqual(saved['aggregation_config'], AGGREGATION_CONFIG)
            for change in ({'architecture': 'v15_xorsgcn_stage1_metric_decoder_success_loss'},
                           {'checkpoint_version': 1}, {'attention_heads': 2},
                           {'graph_output_dim': 10}, {'aggregation_config': {}}):
                with self.subTest(change=change):
                    torch.save({**saved, **change}, checkpoint)
                    with self.assertRaises(ValueError):
                        V15XorSGCNAgent.from_checkpoint(checkpoint)


if __name__ == '__main__':
    unittest.main()
