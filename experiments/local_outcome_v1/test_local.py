"""Run with unittest; all synthetic fixtures are independent of saved results."""
from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
import lo_bootstrap
from core import EV, MCS, FCS
from matching import ImmediateMatcher, RechargeMatcher, check_hard_constraints
from metrics_v15_xorsgcn import episode_business_metrics
from world import World
from lo_matching import (LocalMatcher, diagnose_component, valid_matching,
                         project_allocations, failure_risk, component)
from lo_reward import RewardConfig, Ledger
from lo_env import Engine, NoLegacyReward
from lo_rollout import Buffer, collect
from lo_model import Agent
from lo_ppo import update
from lo_auxiliary import LEGACY_OBJECTIVE, UTILITY_OBJECTIVE, errors, validate
from train import Config, save, main


def ev(index, pos=(114.0, 30.0)):
    result = EV(index, pos, 5., 100.)
    result.need_power = 20.; result.need_charge = True; result.is_normal = False
    result.track = [list(pos), list(pos)]; result.wait_time_steps = 0
    return result


def minimal_row(step, decision, serve=1, value=0.):
    return dict(step=step, decision_id=decision, mcs_id=1, serve_id=serve, value=value)


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.evs = [ev(1), ev(2)]
        self.mcs = MCS(1, [114., 30.], 100.)
        self.fcs = FCS(1, [114., 30.], num_slots=1)
        self.resources = [('MCS', self.mcs), ('FCS', self.fcs)]

    def diagnose(self, cost):
        cost = np.asarray(cost, float); valid = cost < 1e8
        return diagnose_component(self.evs, self.resources, cost, valid,
            np.zeros_like(cost), valid_matching(cost, valid), 0, [self.mcs], [self.fcs])

    def test_indirect_fcs_and_no_mutation(self):
        # Removing MCS still serves its own EV via FCS, but displaces EV2.
        before = (deepcopy(vars(self.mcs)), deepcopy(vars(self.fcs)))
        result = self.diagnose([[.05, .1], [1e9, .3]])
        self.assertEqual(result['actual_count'], 2)
        self.assertEqual(result['alternative_count'], 1)
        self.assertEqual(result['added_ev_ids'], [2])
        self.assertEqual(result['added_providers'], ['FCS'])
        self.assertGreater(result['marginal_credit'], 0.)
        self.assertLessEqual(result['marginal_credit'], 1.)
        self.assertEqual(vars(self.mcs), before[0]); self.assertEqual(vars(self.fcs), before[1])

    def test_redundant_supply_has_zero_marginal_and_signed_profit(self):
        self.evs = self.evs[:1]
        result = self.diagnose([[.05, .1]])
        self.assertEqual(result['marginal_credit'], 0.)
        self.assertLess(result['order_margin_delta'], 0.)  # FCS cheaper supply.

    def test_component_and_reserved_slots(self):
        valid = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], bool)
        self.assertEqual(component(valid, 0), ([0, 1], [0, 1]))
        free = failure_risk(self.evs[1], ([], [self.fcs]), 1)
        _, fs = project_allocations(self.evs, self.resources, [(0, 1)],
            np.zeros((2, 2)), [], [self.fcs])
        self.assertIsNone(self.fcs.slot_target[0])
        self.assertIsNotNone(fs[0].slot_target[0])
        self.assertGreater(failure_risk(self.evs[1], ([], fs), 1), free)

    def test_fcs_only_actual_business_no_fabricated_owner(self):
        matcher = LocalMatcher()
        matcher.match_all([self.evs[0]], [], [self.fcs])
        self.assertEqual(len(matcher.business_events), 1)
        self.assertEqual(matcher.business_events[0]['provider_type'], 'FCS')
        self.assertEqual(matcher.contributions, [])

    def test_formal_reserve_not_just_meeting_energy(self):
        vehicle = ev(1, (114., 30.))
        # Enough to book service, not enough for the required return to FCS.
        self.mcs.remain = 20.01
        far_fcs = FCS(2, [114.03, 30.])
        self.assertFalse(check_hard_constraints(vehicle, 'MCS', self.mcs, [far_fcs])[0])


class LedgerAndTargetTests(unittest.TestCase):
    def test_base_credit_cost_failure_wait_and_duplicate_guards(self):
        ledger = Ledger(RewardConfig()); ledger.register(1, 3)
        event = ledger.service(dict(participation=1., marginal_credit=0.,
            order_margin_delta=-10., mcs_id=3, decision_id=1), 0)
        self.assertEqual(event['service_credit'], .2)
        self.assertLess(event['economic_reward'], 0.)
        ledger.wait(3, 1, 1, True, True, 3)
        self.assertEqual(len(ledger.rows), 1)
        ledger.movement(3, 1., 2, 'dispatch_movement')
        ledger.movement(4, 2., 2, 'recharge_movement')
        self.assertAlmostEqual(ledger.rows[-1]['operating_cost'], .8)
        self.assertAlmostEqual(ledger.unassigned_cost, 1.6)
        budget = ledger.failed(9, dict(step=0, weights={1: 1.}), 2)
        self.assertAlmostEqual(budget, .92 ** 2)
        self.assertEqual(ledger.failed(10, dict(step=0, weights={1: 1.}), 13), 0.)
        self.assertEqual(ledger.failed(11, None, 2), 0.)
        with self.assertRaises(RuntimeError):
            ledger.failed(9, dict(step=0, weights={1: 1.}), 2)
        with self.assertRaises(RuntimeError):
            ledger.register(1, 3)

    def test_multi_event_future_only_censor_and_late_timestamp(self):
        b = Buffer(); b.rows = [minimal_row(0, 1), minimal_row(1, 2),
            minimal_row(3, 3), minimal_row(5, 4, 2), minimal_row(6, 5, 3)]
        events = [dict(decision_id=1, step=0, reward=.2, service_credit=.2),
                  dict(decision_id=2, step=2, reward=.4, service_credit=.4),
                  dict(decision_id=1, step=7, reward=-1., service_credit=0.)]
        cfg = replace(Config(), gamma=.9, success_gamma=.9, gae_lambda=1., auxiliary_objective=LEGACY_OBJECTIVE)
        b.finish(0, events, {1: 4, 2: 6}, 8, cfg)
        self.assertAlmostEqual(b.rows[0]['success_target'], .2 + .4 * .9 ** 2)
        self.assertAlmostEqual(b.rows[1]['success_target'], .4 * .9)
        self.assertEqual(b.rows[2]['success_target'], 0.)
        self.assertTrue(b.rows[3]['success_mask'])
        self.assertFalse(b.rows[4]['success_mask'])
        self.assertAlmostEqual(b.rows[0]['discounted_reward'], .2 - .9 ** 7)
        self.assertAlmostEqual(b.rows[0]['mc_return'], .2 - .9 ** 7 + .4 * .9 ** 2)
        self.assertEqual(b.rows[3]['return_target'], 0.)  # No cross-Serve leakage.


class UtilityTargetTests(unittest.TestCase):
    def test_signed_all_reward_components_fixed_baseline_and_no_cross_serve(self):
        b = Buffer(); b.rows = [minimal_row(0, 1, value=.3), minimal_row(1, 2, value=-.2),
            minimal_row(3, 3, value=.4), minimal_row(5, 4, 2, value=.5), minimal_row(6, 5, 3, value=.1)]
        # Positive service is outweighed by movement/negative economic/failure
        # credits. Late costs keep their physical event timestamps.
        events = [dict(decision_id=1, step=0, reward=.2, service_credit=.2),
                  dict(decision_id=2, step=2, reward=.4, service_credit=.4),
                  dict(decision_id=1, step=7, reward=-1., service_credit=0.),
                  dict(decision_id=4, step=5, reward=3., service_credit=0.)]
        cfg = replace(Config(), gamma=.9, gae_lambda=.7, utility_scale=2.)
        b.finish(0, events, {1: 4, 2: 6}, 8, cfg)
        mc0 = .2 - .9 ** 7 + .4 * .9 ** 2
        self.assertAlmostEqual(b.rows[0]['mc_return'], mc0)
        self.assertAlmostEqual(b.rows[0]['utility_target'], (mc0 - .3) / 2.)
        self.assertAlmostEqual(b.rows[1]['utility_target'], (.4 * .9 + .2) / 2.)
        self.assertAlmostEqual(b.rows[2]['utility_target'], -.4 / 2.)
        self.assertEqual(b.rows[3]['utility_target'], 1.25)  # No [0, 1] clipping.
        self.assertTrue(all(r['utility_mask'] for r in b.rows[:4]))
        self.assertFalse(b.rows[4]['utility_mask'])  # Partial open Serve is unknown.
        self.assertNotIn('success_target', b.rows[0])
        frozen = [r['utility_target'] for r in b.rows]
        for r in b.rows:
            r['advantage'] = 123.
        self.assertEqual([r['utility_target'] for r in b.rows], frozen)

    def test_finite_horizon_open_serve_is_observed_return_not_failure(self):
        b = Buffer(); b.rows = [minimal_row(1, 1, value=.4)]
        event = dict(decision_id=1, step=2, reward=.6, service_credit=0.)
        cfg = replace(Config(), gamma=.9)
        b.finish(0, [event], {}, 3, cfg, episode_complete=True)
        self.assertTrue(b.rows[0]['utility_mask'])
        self.assertAlmostEqual(b.rows[0]['utility_target'], .6 * .9 - .4)

    def test_selected_raw_logits_huber_detached_labels_and_mask(self):
        cfg = Config()
        logits = torch.tensor([[2., -2., 1.], [9., 5., -3.], [1., 2., 3.]], requires_grad=True)
        legacy = torch.zeros_like(logits, requires_grad=True)
        labels = torch.tensor([-4., 7., float('nan')], requires_grad=True)
        batch = dict(action=torch.tensor([1, 0, 2]), mask=torch.ones(3, 3, dtype=torch.bool),
            utility_mask=torch.tensor([True, True, False]), utility_target=labels)
        loss = errors(logits, legacy, batch, cfg)
        torch.testing.assert_close(loss, torch.tensor([1.5, 1.5]))
        loss.sum().backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]]))
        self.assertIsNone(labels.grad); self.assertIsNone(legacy.grad)
        batch['mask'][0, 1] = False
        with self.assertRaises(ValueError):
            errors(logits, legacy, batch, cfg)

    def test_invalid_auxiliary_settings(self):
        for change in (dict(utility_scale=0.), dict(utility_huber_delta=-1.),
                       dict(utility_scale=float('nan')), dict(success_coef=float('inf')),
                       dict(auxiliary_objective='unknown')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(replace(Config(), **change))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1); lo_bootstrap.simulator_cwd()

    def test_both_graphs_replay_gradients_and_checkpoint(self):
        for model in ('xorsgcn', 'gcn'):
            with self.subTest(model=model):
                torch.manual_seed(42)
                agent = Agent(model); cfg = replace(Config(), model=model, max_steps=12, epochs=1, minibatch=64, microbatch=16)
                row, buffer, credits, business = collect(agent, cfg, 1)
                self.assertAlmostEqual(row['reward_reconcile_error'], 0.)
                self.assertAlmostEqual(row['margin_reconcile_error'], 0.)
                self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in agent.actor.modules()))
                # Supervision reaches graph AND actual policy score; the Actor
                # architecture/forward and old success head are untouched.
                batch = buffer.batch(range(len(buffer)), 'cpu')
                changed_context = batch['context'].clone(); changed_context[:, 1:] += 10.
                self.assertTrue(torch.equal(agent.actor(batch['states'], batch['candidates'], batch['context'])[0],
                    agent.actor(batch['states'], batch['candidates'], changed_context)[0]))
                logits, success = agent.actor(batch['states'], batch['candidates'], batch['context'])
                errors(logits, success, batch, cfg).mean().backward()
                self.assertGreater(sum(p.grad.abs().sum().item() for p in agent.actor.graph_encoder.parameters() if p.grad is not None), 0.)
                self.assertIsNone(agent.actor.success_bias.grad)
                self.assertTrue(all(p.grad is None for p in agent.critic.parameters()))
                if model == 'xorsgcn':
                    for layer in agent.actor.graph_encoder.layers:
                        self.assertGreater(layer.W_B.weight.grad.abs().sum().item(), 0.)
                        self.assertGreater(layer.W_U.weight.grad.abs().sum().item(), 0.)
                frozen_targets = [r['utility_target'] for r in buffer.rows]
                agent.actor_optimizer.zero_grad(set_to_none=True)
                metrics = update(agent, buffer, cfg, 1)
                self.assertLess(metrics['preupdate_logprob_max_abs_error'], 2e-5)
                self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
                self.assertIn('utility_huber_loss', metrics)
                self.assertNotIn('success_brier_after', metrics)
                self.assertEqual([r['utility_target'] for r in buffer.rows], frozen_targets)
                with tempfile.TemporaryDirectory(prefix='local_checkpoint_') as directory:
                    path = Path(directory) / 'test.pt'
                    save(agent, path, cfg, 1, 1, {}, {})
                    restored, meta = Agent.load(path, optimizers=True)
                    self.assertEqual(meta['episode'], 1)
                    for p, q in zip(agent.actor.parameters(), restored.actor.parameters()):
                        self.assertTrue(torch.equal(p, q))
                    self.assertTrue(restored.actor_optimizer.state)

    def test_utility_and_legacy_identical_collection_actor_critic_reward_and_gae(self):
        # A supervision-only revision must not alter inference, physical events,
        # reward routing, old values/logprobs, GAE, or Critic targets.
        for model in ('xorsgcn', 'gcn'):
            with self.subTest(model=model):
                torch.manual_seed(23); agent = Agent(model)
                cfg = replace(Config(), model=model, max_steps=12, epochs=1, minibatch=64, microbatch=16)
                state = deepcopy(agent.actor.state_dict())
                legacy_cfg = replace(cfg, auxiliary_objective=LEGACY_OBJECTIVE)
                new_row, new, new_credits, new_events = collect(agent, cfg, 1)
                old_row, old, old_credits, old_events = collect(agent, legacy_cfg, 1)
                self.assertEqual(new_credits, old_credits); self.assertEqual(new_events, old_events)
                for field in ('episode_local_reward', 'charge_success_rate', 'total_ev_charging_net_profit',
                              'service_reward', 'failure_reward', 'economic_reward', 'wait_reward'):
                    self.assertEqual(new_row[field], old_row[field])
                for x, y in zip(new.rows, old.rows):
                    for field in ('action', 'old_log_prob', 'value', 'discounted_reward', 'undiscounted_reward',
                                  'duration', 'advantage', 'return_target', 'mc_return'):
                        self.assertEqual(x[field], y[field], field)
                    for field in ('candidates', 'mask', 'context', 'global_state'):
                        np.testing.assert_array_equal(x[field], y[field])
                self.assertTrue(all(torch.equal(state[k], agent.actor.state_dict()[k]) for k in state))
                baseline = Agent(model)
                baseline.actor.load_state_dict(agent.actor.state_dict())
                baseline.critic.load_state_dict(agent.critic.state_dict())
                update(agent, new, cfg, 1)
                legacy_metrics = update(baseline, old, legacy_cfg, 1)
                self.assertIn('success_brier_after', legacy_metrics)
                self.assertTrue(all(torch.equal(p, q) for p, q in zip(
                    agent.critic.parameters(), baseline.critic.parameters())))

    def test_microbatch_update_equivalence(self):
        torch.manual_seed(7); a = Agent('xorsgcn'); b = Agent('xorsgcn')
        b.actor.load_state_dict(a.actor.state_dict()); b.critic.load_state_dict(a.critic.state_dict())
        cfg = replace(Config(), max_steps=6, epochs=1, minibatch=128, microbatch=128)
        _, buffer, _, _ = collect(a, cfg, 1)
        ma = update(a, deepcopy(buffer), cfg, 1)
        mb = update(b, deepcopy(buffer), replace(cfg, microbatch=7), 1)
        for name in ('actor', 'critic'):
            pairs = list(zip(getattr(a, name).parameters(), getattr(b, name).parameters()))
            error = max((p - q).abs().max().item() for p, q in pairs)
            self.assertTrue(all((p.grad is None) == (q.grad is None) for p, q in pairs))
            # The untouched legacy success_bias intentionally has no gradient
            # under policy-logit utility supervision.
            active = [(p, q) for p, q in pairs if p.grad is not None]
            relative_gradient = (sum((p.grad-q.grad).square().sum().item() for p, q in active)
                / sum(p.grad.square().sum().item() for p, _ in active)) ** .5
            # FP32 summation order differs. Adam can amplify tiny near-zero
            # gradients; prove gradient equivalence, not bit-identical weights.
            self.assertLess(relative_gradient, 1e-5, name)
            self.assertLess(error, 5e-5, name)
        self.assertAlmostEqual(ma['actor_total_loss'], mb['actor_total_loss'], places=5)

    def test_actual_entry_append_and_exact_cpu_resume(self):
        with tempfile.TemporaryDirectory(prefix='local_entry_') as directory:
            args = ['--device', 'cpu', '--model', 'gcn', '--max-steps', '6', '--episodes-per-update', '2',
                    '--epochs', '1', '--minibatch', '64', '--microbatch', '16', '--eval-count', '1',
                    '--eval-every', '4', '--checkpoint-every', '2']
            whole = Path(directory) / 'whole'; split = Path(directory) / 'split'
            main(args + ['--episodes', '4', '--output-dir', str(whole)])
            main(args + ['--episodes', '2', '--output-dir', str(split)])
            main(args + ['--episodes', '4', '--output-dir', str(split), '--resume', str(split / 'checkpoints/latest_model.pt')])
            first = torch.load(whole / 'checkpoints/latest_model.pt', weights_only=False)
            second = torch.load(split / 'checkpoints/latest_model.pt', weights_only=False)
            for key in ('actor', 'critic'):
                self.assertTrue(all(torch.equal(first[key][k], second[key][k]) for k in first[key]))
            import csv, json
            with (split / 'training_log.csv').open() as f:
                self.assertEqual([int(r['episode']) for r in csv.DictReader(f)], [1, 2, 3, 4])
            for name in ('credit_events.jsonl', 'business_events.jsonl'):
                with (split / name).open() as f:
                    self.assertTrue(all(1 <= json.loads(line)['episode'] <= 4 for line in f))
            self.assertTrue((split / 'convergence_curves.png').is_file())

    def test_full_physics_parity(self):
        for model, seed in (('xorsgcn', 42), ('gcn', 4000)):
            with self.subTest(model=model, seed=seed):
                torch.manual_seed(42); agent = Agent(model)
                engine = Engine(seed, 200, RewardConfig())
                baseline = World(seed, verbose=False); baseline.reward_builder = NoLegacyReward()
                # Engine keeps the newly constructed scene's positions/energy.
                baseline.match_and_get_neibor()
                recharge = RechargeMatcher()
                for _ in range(200):
                    prepared = engine.prepare(agent)
                    requests = [m for m, action in zip(baseline.agents, prepared.actions)
                        if isinstance(m, MCS) and action.get('requested_mode') == 'Recharge']
                    recharge.match_all(requests, baseline.FCSs)
                    baseline.update(deepcopy(prepared.actions)); baseline.step_finish(); baseline.match_and_get_neibor()
                    done = engine.execute(prepared)
                    for x, y in zip(engine.world.EVs + engine.world.MCSs, baseline.EVs + baseline.MCSs):
                        np.testing.assert_allclose(x.pos, y.pos, atol=1e-12)
                        self.assertAlmostEqual(x.remain, y.remain, places=10)
                    for x, y in zip(engine.world.EVs, baseline.EVs):
                        self.assertEqual((x.is_charged, x.fail_charge, x.charge_provider_type, x.charge_provider_id),
                                         (y.is_charged, y.fail_charge, y.charge_provider_type, y.charge_provider_id))
                    for key, value in episode_business_metrics(baseline).items():
                        other = engine.current[key]
                        if not (math.isnan(value) and math.isnan(other)):
                            self.assertAlmostEqual(value, other, places=8, msg=key)
                    if done:
                        break
                self.assertEqual(engine.step, 200)
                self.assertGreater(engine.world.mcs_recharge_travel_kwh, 0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
