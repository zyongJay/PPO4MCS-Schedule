"""Formula, initialization, routing, masks, PPO, inference and resume checks."""
from contextlib import redirect_stdout
from copy import deepcopy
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
from .model import PairInteraction
from experiments.candidate_supply_demand_v1 import test_readout as legacy_tests
from experiments.candidate_supply_demand_v1.evaluation import evaluate as protocol
from xa_encoder import XorAttentionLayer
from xa_rollout import collect
from lo_env import Engine


class InteractionTests(unittest.TestCase):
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

    def test_configuration_and_historical_source_fingerprints_unchanged(self):
        previous = asdict(train.parent.Config())
        for key, value in asdict(train.Config()).items():
            if key not in ('model', 'readout_version'):
                self.assertEqual(value, previous[key], key)
        train.validate_config(train.Config())
        for changes in (dict(model='wrong'), dict(readout_version='wrong'), dict(success_coef=.01),
                        dict(edge_coef=.01), dict(auxiliary_objective='action_utility_v1'),
                        dict(raw_feature_mask='masked'), dict(seed=4100, episodes=1)):
            with self.assertRaises(ValueError):
                train.validate_config(replace(train.Config(), **changes))
        old_sources = train.parent.source_hashes()
        frozen = json.loads((runtime.control.OUTPUT / 'config.json').read_text())['source_sha256']
        self.assertEqual(old_sources, frozen)
        current = train.source_hashes()
        self.assertTrue(all(current[p] == value for p, value in old_sources.items()))
        expected = deepcopy(train.parent.AGGREGATION_CONFIG)
        expected['readout'] = train.AGGREGATION_CONFIG['readout']
        self.assertEqual(expected, train.AGGREGATION_CONFIG)

    def test_initialization_existing_parameters_and_rng_are_preserved(self):
        rng_after = torch.get_rng_state()
        torch.manual_seed(42)
        previous = runtime.control.Agent()
        self.assertTrue(torch.equal(rng_after, torch.get_rng_state()))
        for name in ('graph_encoder', 'channels'):
            before = getattr(previous.actor, name).state_dict()
            after = getattr(self.agent.actor, name).state_dict()
            for key, value in before.items():
                torch.testing.assert_close(value, after[key], rtol=0, atol=0)
        torch.testing.assert_close(previous.actor.stay_tokens, self.agent.actor.stay_tokens, rtol=0, atol=0)
        for key, value in previous.critic.state_dict().items():
            torch.testing.assert_close(value, self.agent.critic.state_dict()[key], rtol=0, atol=0)
        for index in (0, 2, 4):
            old, new = previous.actor.scorer[index], self.agent.actor.scorer[index]
            weight = new.weight[:, :266] if index == 0 else new.weight
            torch.testing.assert_close(old.weight, weight, rtol=0, atol=0)
            torch.testing.assert_close(old.bias, new.bias, rtol=0, atol=0)
        self.assertGreater(self.agent.actor.scorer[0].weight[:, 266:].abs().sum().item(), 0)
        self.assertEqual(sum(p.numel() for p in self.agent.actor.parameters()), 65221)
        self.assertEqual(sum(p.numel() for p in self.agent.critic.parameters()), 82721)
        self.assertTrue(all(type(layer) is XorAttentionLayer for layer in self.agent.actor.graph_encoder.layers))
        self.assertIs(runtime.control.Actor, train.parent.runtime.Actor)
        self.assertNotEqual(runtime.control.Actor, runtime.Actor)
        self.assertFalse(any(isinstance(m, (torch.nn.Dropout, torch.nn.modules.batchnorm._BatchNorm))
                             for m in self.agent.actor.modules()))

    def test_pair_formula_and_finite_gradients(self):
        pair = PairInteraction()
        own, target = torch.randn(2, 3, 32, requires_grad=True), torch.randn(2, 3, 32, requires_grad=True)
        a, t = pair.mcs_projection(own), pair.ev_projection(target)
        expected = torch.cat((a, t, a * t, (a - t).abs()), -1)
        torch.testing.assert_close(pair.pair_features(own, target), expected, rtol=0, atol=0)
        actual = pair(own, target)
        self.assertEqual(actual.shape, (2, 3, 32))
        torch.testing.assert_close(actual, pair.compress(expected), rtol=0, atol=0)
        actual.square().sum().backward()
        for value in (own.grad, target.grad, *(p.grad for p in pair.parameters())):
            self.assertIsNotNone(value)
            self.assertTrue(torch.isfinite(value).all())
            self.assertGreater(value.abs().sum().item(), 0)

    def test_one_graph_pass_legacy_features_and_second_layer_cross_pairs(self):
        states, candidates, context = self.tensors()
        torch.manual_seed(42)
        previous = runtime.control.Agent()
        recorded = []
        hook = previous.actor.scorer.register_forward_pre_hook(lambda module, args: recorded.append(args[0]))
        try:
            with torch.no_grad():
                previous.actor(states, candidates, context)
        finally:
            hook.remove()
        actor = self.agent.actor
        with torch.no_grad(), patch.object(actor.graph_encoder, 'stages', wraps=actor.graph_encoder.stages) as stages:
            features = actor.readout_features(states, candidates, context)
            self.assertEqual(stages.call_count, 1)
        self.assertEqual(features.shape[-1], 330)
        torch.testing.assert_close(features[..., :266], recorded[0], rtol=0, atol=0)
        # Legacy block order: ownB,ownU,targetB,targetU, demandB/U,supplyB/U,...
        own_b, own_u = features[..., :32], features[..., 32:64]
        target_b, target_u = features[..., 64:96], features[..., 96:128]
        present = ((candidates[..., 6] >= 0) | (candidates[..., 7] > .5))[..., None]
        with torch.no_grad():
            demand = actor.demand_interaction(own_b, target_u) * present
            supply = actor.supply_interaction(own_u, target_b) * present
        torch.testing.assert_close(features[..., 266:298], demand, rtol=0, atol=0)
        torch.testing.assert_close(features[..., 298:330], supply, rtol=0, atol=0)
        # Extra columns are active in the initial policy, not a disabled branch.
        with torch.no_grad():
            actual, auxiliary = actor(states, candidates, context)
            zeroed = features.clone()
            zeroed[..., 266:] = 0
            disabled = actor.scorer(zeroed).squeeze(-1)
        self.assertGreater((actual - disabled).abs().max().item(), 1e-8)
        self.assertTrue(torch.equal(auxiliary, torch.zeros_like(actual)))

    def test_stay_reuses_original_tokens_padding_features_and_gradients_zero(self):
        states, candidates, context = self.tensors()
        states, candidates, context = states[:1], candidates[:1, :2].clone(), context[:1]
        candidates[..., 6:8] = 0
        candidates[:, 0, 6], candidates[:, 0, 7] = -1, 1
        candidates[:, 1, 6], candidates[:, 1, 7] = -1, 0
        actor = self.agent.actor
        features = actor.readout_features(states, candidates, context)
        torch.testing.assert_close(features[:, 0, 64:96], actor.stay_tokens[0][None], rtol=0, atol=0)
        torch.testing.assert_close(features[:, 0, 96:128], actor.stay_tokens[1][None], rtol=0, atol=0)
        self.assertTrue(torch.equal(features[:, 1, 266:], torch.zeros_like(features[:, 1, 266:])))
        features[:, 1, 266:].sum().backward()
        for name in ('demand_interaction', 'supply_interaction'):
            for p in getattr(actor, name).parameters():
                self.assertIsNotNone(p.grad)
                self.assertEqual(p.grad.abs().sum().item(), 0)
        actor.zero_grad(set_to_none=True)
        actor.readout_features(states, candidates, context)[:, 0, 266:].square().sum().backward()
        self.assertTrue(torch.isfinite(actor.stay_tokens.grad).all())
        self.assertTrue((actor.stay_tokens.grad.abs().sum(-1) > 0).all())

    def test_original_xor_truth_table_and_stage_outputs(self):
        legacy_tests.ReadoutTests.test_stage_outputs_exactly_match_original_and_two_hop_xor_truth_table(self)

    def test_original_demand_supply_masks_and_empty_sets(self):
        legacy_tests.ReadoutTests.test_masks_share_actual_demand_exclude_self_keep_busy_resources_and_empty_safe(self)

    def test_candidate_permutation_and_mixed_graph_batch_isolation(self):
        legacy_tests.ReadoutTests.test_candidate_permutation_and_mixed_graph_batch_independence(self)

    def test_ev_order_permutation_invariance(self):
        legacy_tests.ReadoutTests.test_ev_node_permutation_invariance(self)

    def test_real_ppo_replay_zero_auxiliary_updates_new_and_old_parameters(self):
        with patch('lo_auxiliary.errors', side_effect=AssertionError('Auxiliary should never run')):
            row, buffer, _, _ = collect(self.agent, self.cfg, 1)
            self.assertLessEqual(len(buffer.graphs), self.cfg.max_steps)
            self.assertFalse(any(key.startswith(('success_', 'utility_')) for key in buffer.rows[0]))
            names = ('demand_interaction', 'supply_interaction')
            before = {name: deepcopy(getattr(self.agent.actor, name).state_dict()) for name in names}
            old_graph = self.agent.actor.graph_encoder.layers[1].W_U.weight.detach().clone()
            old_critic = self.agent.critic.graph_encoder.layers[1].W_B.weight.detach().clone()
            metrics = train.parent.update(self.agent, buffer, self.cfg, 1)
        self.assertLess(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        self.assertEqual(metrics['auxiliary_loss'], 0)
        self.assertEqual(metrics['auxiliary_observed'], 0)
        self.assertAlmostEqual(metrics['actor_total_loss'], metrics['actor_loss'] - .01 * metrics['entropy'], places=6)
        optimizer_ids = {id(p) for group in self.agent.actor_optimizer.param_groups for p in group['params']}
        for name in names:
            module = getattr(self.agent.actor, name)
            self.assertTrue(all(id(p) in optimizer_ids for p in module.parameters()))
            self.assertTrue(any(not torch.equal(value, module.state_dict()[key])
                                for key, value in before[name].items()))
        self.assertFalse(torch.equal(old_graph, self.agent.actor.graph_encoder.layers[1].W_U.weight))
        self.assertFalse(torch.equal(old_critic, self.agent.critic.graph_encoder.layers[1].W_B.weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in self.agent.actor.parameters()))
        self.assertLess(abs(row['reward_reconcile_error']), 1e-8)

    def test_full200_training_vs_reward_free_inference_parity(self):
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

    def test_training_entry_checkpoint_load_resume_and_version_isolation(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as captured:
            output = Path(directory) / 'run'
            before_config, before_agent = train.base.Config, train.base.Agent
            train.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '1',
                        '--max-steps', '8', '--episodes-per-update', '1', '--epochs', '1',
                        '--minibatch', '128', '--microbatch', '32', '--eval-count', '1'])
            self.assertIs(train.base.Config, before_config)
            self.assertIs(train.base.Agent, before_agent)
            config = json.loads((output / 'config.json').read_text())
            self.assertEqual(config['aggregation']['readout']['scorer'], [330, 64, 32, 1])
            self.assertEqual(config['aggregation']['routing'], train.parent.AGGREGATION_CONFIG['routing'])
            self.assertEqual(config['actor_parameters'], 65221)
            self.assertEqual(config['critic_parameters'], 82721)
            self.assertFalse(config['teacher_enabled'])
            self.assertFalse(config['graph_diagnostics'])
            self.assertTrue((output / 'convergence_curves.png').is_file())
            self.assertEqual(config['source_sha256'], train.source_hashes())
            checkpoint = output / 'checkpoints/latest_model.pt'
            loaded, _ = runtime.Agent.load(checkpoint, optimizers=True)
            self.assertTrue(loaded.actor_optimizer.state)
            self.assertTrue(loaded.critic_optimizer.state)
            policy, _ = inference.InferenceAgent.load(checkpoint)
            states, candidates, context = self.tensors()
            loaded.actor.eval()
            with torch.no_grad():
                torch.testing.assert_close(loaded.actor(states, candidates, context)[0],
                                           policy.actor(states, candidates, context)[0], rtol=2e-6, atol=2e-7)
            with self.assertRaises(ValueError):
                runtime.control.Agent.load(checkpoint)
            with self.assertRaises(ValueError):
                runtime.Agent.load(runtime.control.OUTPUT / 'checkpoints/latest_model.pt')
            with self.assertRaises(ValueError):
                inference.InferenceAgent.load(runtime.control.OUTPUT / 'checkpoints/latest_model.pt')
            with self.assertRaises(RuntimeError):
                policy.choose([], 1.)
            with self.assertRaises(ValueError):
                train.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '1'])
            train.main(['--device', 'cpu', '--output-dir', str(output), '--episodes', '2', '--resume', str(checkpoint)])
            self.assertEqual(json.loads((output / 'completed.json').read_text())['episode'], 2)
            self.assertIn('COMPLETE', captured.getvalue())


if __name__ == '__main__':
    unittest.main()
