"""PPO-only mathematics, reference parity, gradients and actual-entry tests."""
from copy import deepcopy
from dataclasses import asdict, replace
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import po_bootstrap
import numpy as np
import torch
from mg_encoder import MeanNeighborhood, MeanConcatLayer
from mg_model import Agent as MeanAgent
from lo_rollout import Buffer as ReferenceBuffer, collect as reference_collect
from lo_ppo import update as reference_update
from po_model import Agent
from po_rollout import Buffer, collect
from po_ppo import update, require_ppo_only
from experiments.mean_gcn_ppo_only_local_outcome_v1.train import Config, common, main, save


def minimal_row(step, decision, serve=1, value=0.):
    return dict(step=step, decision_id=decision, mcs_id=1, serve_id=serve, value=value)


class PpoOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        po_bootstrap.mg_bootstrap.lo_bootstrap.simulator_cwd()

    def test_defaults_differ_only_by_auxiliary(self):
        expected = asdict(common.Config())
        expected.update(success_coef=0., auxiliary_objective='none')
        self.assertEqual(asdict(Config()), expected)
        for change in (dict(success_coef=.1), dict(success_coef=float('nan')),
                       dict(auxiliary_objective='action_utility_v1'),
                       dict(auxiliary_objective='service_credit_brier_v1')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                require_ppo_only(replace(Config(), **change))

    def test_network_initialization_shapes_and_parameter_counts_identical(self):
        torch.manual_seed(42); own = Agent()
        torch.manual_seed(42); ref = MeanAgent()
        self.assertIs(type(own.actor).forward, type(ref.actor).forward)
        self.assertIs(type(own.critic).forward, type(ref.critic).forward)
        for name, count in (('actor', 19556), ('critic', 80609)):
            a, b = getattr(own, name), getattr(ref, name)
            self.assertEqual(sum(p.numel() for p in a.parameters()), count)
            self.assertEqual(a.state_dict().keys(), b.state_dict().keys())
            self.assertTrue(all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items()))
            self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in a.modules()))
        self.assertEqual(sum(p.numel() for p in own.actor.graph_encoder.layers.parameters()), 10176)
        self.assertTrue(set(map(id, own.actor.parameters())).isdisjoint(map(id, own.critic.parameters())))

    def test_mean_concat_operator_self_dedup_and_empty(self):
        states = torch.tensor([[[2.], [4.], [8.]]])
        edges = tuple(torch.tensor(x) for x in ([0, 0, 0, 0], [0, 0, 0, 0], [1, 2, 2, 0]))
        neighbors = MeanNeighborhood.from_edges(edges, 1, 3, states)
        torch.testing.assert_close(neighbors.mean(states), torch.tensor([[[6.], [0.], [0.]]]))
        layer = MeanConcatLayer(1, 1)
        with torch.no_grad():
            layer.linear.weight.copy_(torch.tensor([[3., 5.]]))
        torch.testing.assert_close(layer(states, neighbors), torch.nn.functional.silu(torch.tensor([[[28.], [20.], [40.]]])))

    def test_same_gae_delayed_credit_and_no_cross_serve_without_labels(self):
        rows = [minimal_row(0, 1, value=.3), minimal_row(1, 2, value=-.2),
                minimal_row(3, 3, value=.4), minimal_row(5, 4, 2, value=.5)]
        credits = [dict(decision_id=1, step=0, reward=.2, service_credit=.2),
                   dict(decision_id=2, step=2, reward=.4, service_credit=.4),
                   dict(decision_id=1, step=7, reward=-1., service_credit=0.)]
        own, ref = Buffer(), ReferenceBuffer()
        own.rows, ref.rows = deepcopy(rows), deepcopy(rows)
        cfg = replace(Config(), gamma=.9)
        own.finish(0, credits, {1: 4, 2: 6}, 8, cfg)
        ref.finish(0, credits, {1: 4, 2: 6}, 8, replace(common.Config(), gamma=.9))
        for a, b in zip(own.rows, ref.rows):
            self.assertEqual(a, {k: v for k, v in b.items() if not k.startswith('success_')})
            self.assertFalse(any(k.startswith(('success_', 'utility_')) for k in a))
        self.assertAlmostEqual(own.rows[0]['mc_return'], .2 - .9 ** 7 + .4 * .9 ** 2)
        self.assertEqual(own.rows[3]['mc_return'], 0.)
        # Reward still works even if an auxiliary-only field is not readable.
        own.rows = deepcopy(rows)
        own.finish(0, [{**e, 'service_credit': object()} for e in credits], {1: 4, 2: 6}, 8, cfg)
        with self.assertRaises(RuntimeError):
            own.finish(0, [dict(decision_id=999, step=0, reward=1.)], {}, 8, cfg)

    def test_full_episode_reward_physics_actions_and_critic_targets_parity(self):
        torch.manual_seed(42); agent = Agent()
        cfg = Config()
        own_row, own, own_credits, own_events = collect(agent, cfg, 1)
        ref_row, ref, ref_credits, ref_events = reference_collect(agent, common.Config(), 1)
        self.assertEqual(own_credits, ref_credits); self.assertEqual(own_events, ref_events)
        for k, value in own_row.items():
            if k != 'rollout_seconds':
                self.assertEqual(value, ref_row[k], k)
        self.assertEqual(own_row['steps'], 200)
        self.assertGreater(own_row['actual_operating_cost'], 0.)
        self.assertEqual(len(own.rows), len(ref.rows))
        self.assertEqual(len(own.graphs), len(ref.graphs))
        self.assertLess(len(own.graphs), len(own.rows))
        for a, b in zip(own.graphs, ref.graphs):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(own.rows, ref.rows):
            for k, value in a.items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(value, b[k])
                else:
                    self.assertEqual(value, b[k], k)

    def test_no_auxiliary_code_path_and_ppo_encoder_gradients(self):
        torch.manual_seed(42); agent = Agent()
        cfg = replace(Config(), max_steps=12, epochs=1, minibatch=64, microbatch=16)
        before_bias = agent.actor.success_bias.detach().clone()
        with patch('lo_rollout.Buffer.finish', side_effect=AssertionError('auxiliary label path used')), \
             patch('lo_auxiliary.errors', side_effect=AssertionError('auxiliary loss used')):
            row, buffer, _, _ = collect(agent, cfg, 1)
            batch = buffer.batch(range(len(buffer)), 'cpu')
            self.assertFalse(any(k.startswith(('success_', 'utility_')) for k in batch))
            metrics = update(agent, buffer, cfg, 1)
        self.assertEqual(metrics['auxiliary_loss'], 0.)
        self.assertEqual(metrics['auxiliary_observed'], 0)
        self.assertAlmostEqual(metrics['actor_total_loss'], metrics['actor_loss'] - cfg.entropy_coef * metrics['entropy'], places=6)
        self.assertLess(metrics['preupdate_logprob_max_abs_error'], 2e-5)
        self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
        self.assertEqual(row['reward_reconcile_error'], 0.)
        self.assertIsNone(agent.actor.success_bias.grad)
        self.assertTrue(torch.equal(agent.actor.success_bias, before_bias))
        for net in (agent.actor, agent.critic):
            for layer in net.graph_encoder.layers:
                self.assertGreater(layer.linear.weight.grad.abs().sum().item(), 0.)

    def test_matches_existing_ppo_when_legacy_coefficient_is_zero(self):
        torch.manual_seed(7); own = Agent(); ref = MeanAgent()
        ref.actor.load_state_dict(own.actor.state_dict()); ref.critic.load_state_dict(own.critic.state_dict())
        cfg = replace(Config(), max_steps=6, epochs=1, minibatch=64, microbatch=16)
        ref_cfg = replace(common.Config(), max_steps=6, epochs=1, minibatch=64, microbatch=16, success_coef=0.)
        _, a, _, _ = collect(own, cfg, 1)
        _, b, _, _ = reference_collect(ref, ref_cfg, 1)
        ma, mb = update(own, a, cfg, 1), reference_update(ref, b, ref_cfg, 1)
        for name in ('actor', 'critic'):
            for p, q in zip(getattr(own, name).parameters(), getattr(ref, name).parameters()):
                torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)
        for field in ('actor_loss', 'actor_total_loss', 'critic_loss', 'entropy'):
            self.assertAlmostEqual(ma[field], mb[field], places=6)

    def test_microbatch_gradient_equivalence(self):
        torch.manual_seed(7); a = Agent(); b = Agent()
        b.actor.load_state_dict(a.actor.state_dict()); b.critic.load_state_dict(a.critic.state_dict())
        cfg = replace(Config(), max_steps=6, epochs=1, minibatch=128, microbatch=128)
        _, buffer, _, _ = collect(a, cfg, 1)
        ma = update(a, deepcopy(buffer), cfg, 1)
        mb = update(b, deepcopy(buffer), replace(cfg, microbatch=7), 1)
        for name in ('actor', 'critic'):
            named_pairs = [(key, p, q) for (key, p), (_, q) in zip(
                getattr(a, name).named_parameters(), getattr(b, name).named_parameters())]
            pairs = [(p, q) for _, p, q in named_pairs]
            self.assertTrue(all((p.grad is None) == (q.grad is None) for p, q in pairs))
            active = [(p, q) for p, q in pairs if p.grad is not None]
            relative = (sum((p.grad-q.grad).square().sum().item() for p, q in active) /
                        sum(p.grad.square().sum().item() for p, q in active)) ** .5
            self.assertLess(relative, 1e-5, name)
            for key, p, q in named_pairs:
                if name == 'actor' and key == 'relation_bias.2.bias':
                    # A common offset of all logits has exactly zero analytic
                    # PPO/entropy gradient. FP32 cancellation leaves ~1e-9;
                    # Adam can amplify it without changing the policy. Keep
                    # the original Actor/optimizer, verify this case explicitly.
                    self.assertLess(max(p.grad.abs().max().item(), q.grad.abs().max().item()), 1e-7)
                else:
                    self.assertLess((p-q).abs().max().item(), 5e-5, (name, key))
        batch = buffer.batch(range(len(buffer)), 'cpu')
        with torch.no_grad():
            pa = a.distribution(a.actor(batch['states'], batch['candidates'], batch['context'])[0], batch['mask']).probs
            pb = b.distribution(b.actor(batch['states'], batch['candidates'], batch['context'])[0], batch['mask']).probs
        torch.testing.assert_close(pa, pb, atol=2e-6, rtol=1e-5)
        self.assertAlmostEqual(ma['actor_total_loss'], mb['actor_total_loss'], places=6)

    def test_checkpoint_version_parameters_and_optimizer_restore(self):
        torch.manual_seed(42); agent = Agent()
        cfg = replace(Config(), max_steps=6, epochs=1, minibatch=64, microbatch=16)
        _, buffer, _, _ = collect(agent, cfg, 1); update(agent, buffer, cfg, 1)
        with tempfile.TemporaryDirectory(prefix='ppo_only_checkpoint_') as directory:
            path = Path(directory) / 'test.pt'
            save(agent, path, cfg, 1, 1, {}, {})
            restored, meta = Agent.load(path, optimizers=True)
            self.assertEqual(meta['config']['auxiliary_objective'], 'none')
            self.assertTrue(restored.actor_optimizer.state)
            for name in ('actor', 'critic'):
                self.assertTrue(all(torch.equal(v, getattr(restored, name).state_dict()[k])
                    for k, v in getattr(agent, name).state_dict().items()))
            with self.assertRaises(ValueError):
                MeanAgent.load(path)

    def test_actual_entry_append_six_curves_and_exact_cpu_resume(self):
        with tempfile.TemporaryDirectory(prefix='ppo_only_entry_') as directory:
            root = Path(directory)
            args = ['--device', 'cpu', '--max-steps', '6', '--episodes-per-update', '2',
                '--epochs', '1', '--minibatch', '64', '--microbatch', '16', '--eval-count', '1',
                '--eval-every', '4', '--checkpoint-every', '2']
            main(args + ['--episodes', '4', '--output-dir', str(root/'whole')])
            main(args + ['--episodes', '2', '--output-dir', str(root/'split')])
            main(args + ['--episodes', '4', '--output-dir', str(root/'split'), '--resume', str(root/'split/checkpoints/latest_model.pt')])
            a = torch.load(root/'whole/checkpoints/latest_model.pt', weights_only=False)
            b = torch.load(root/'split/checkpoints/latest_model.pt', weights_only=False)
            for name in ('actor', 'critic'):
                self.assertTrue(all(torch.equal(a[name][k], b[name][k]) for k in a[name]))
            with (root/'split/training_log.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r['episode']) for r in rows], [1, 2, 3, 4])
            self.assertTrue(all(float(r['auxiliary_loss']) == 0 for r in rows))
            c = json.loads((root/'split/config.json').read_text())
            self.assertEqual(c['auxiliary_schedule'], 'disabled')
            self.assertFalse(c['auxiliary_contract']['labels_generated'])
            self.assertEqual(c['actor_parameters'] + c['critic_parameters'], 100165)
            self.assertTrue((root/'split/convergence_curves.png').is_file())
            self.assertIs(common.plot, __import__('experiments.mean_gcn_ppo_only_local_outcome_v1.train', fromlist=['plot']).plot)
            with self.assertRaises(ValueError):
                main(args + ['--episodes', '4', '--output-dir', str(root/'split')])


if __name__ == '__main__':
    unittest.main(verbosity=2)
