"""Compact local-only SMDP buffer; frozen action-utility/legacy targets."""
from collections import defaultdict
import time
import numpy as np
import torch
from lo_env import Engine
from lo_auxiliary import LEGACY_OBJECTIVE, objective, validate


class Buffer:
    def __init__(self):
        self.graphs, self.rows = [], []

    def __len__(self):
        return len(self.rows)

    def add(self, prepared, step, episode):
        if not prepared.observations:
            return
        graph_id = len(self.graphs)
        self.graphs.append(prepared.observations[0]['low_self_state'][1:].copy())
        for i, obs in enumerate(prepared.observations):
            action = prepared.actions[prepared.action_indices[i]]
            self.rows.append(dict(graph_id=graph_id, own=float(obs['low_self_state'][0]),
                candidates=obs['low_candidates'].copy(), mask=obs['low_candidate_mask'].copy(),
                global_state=prepared.global_state.copy(), context=prepared.context.copy(),
                action=prepared.selected[i], old_log_prob=prepared.log_probs[i], value=prepared.values[i],
                mcs_id=prepared.mcs_ids[i], step=step, episode=episode,
                decision_id=int(action['low_decision_id']), serve_id=int(action['serve_option_id'])))

    def finish(self, first, credits, closed, horizon, cfg, *, episode_complete=False):
        validate(cfg)
        legacy = objective(cfg) == LEGACY_OBJECTIVE
        rows = self.rows[first:]
        by_id = {r['decision_id']: r for r in rows}
        if len(by_id) != len(rows):
            raise RuntimeError('Duplicate decision within episode')
        positive = defaultdict(list)
        for row in rows:
            row['discounted_reward'] = 0.; row['undiscounted_reward'] = 0.
        for event in credits:
            row = by_id.get(event['decision_id'])
            if row is None or event['step'] < row['step']:
                raise RuntimeError('Unknown/future owner for reward')
            delay = event['step'] - row['step']
            row['discounted_reward'] += cfg.gamma ** delay * event['reward']
            row['undiscounted_reward'] += event['reward']
            if legacy and event['service_credit'] > 0:
                positive[(row['mcs_id'], row['serve_id'])].append((event['step'], event['service_credit']))
        groups = defaultdict(list)
        for row in rows:
            groups[(row['mcs_id'], row['serve_id'])].append(row)
        for key, items in groups.items():
            following, next_adv, next_mc = None, 0., 0.
            for row in reversed(items):
                end = following['step'] if following is not None else closed.get(row['serve_id'], horizon)
                duration = end - row['step']
                if duration <= 0:
                    raise RuntimeError('Invalid local duration')
                discount = cfg.gamma ** duration
                bootstrap = following['value'] if following is not None else 0.
                delta = row['discounted_reward'] + discount * bootstrap - row['value']
                advantage = delta + discount * cfg.gae_lambda * next_adv
                monte_carlo = row['discounted_reward'] + discount * next_mc
                row.update(duration=duration, advantage=advantage, return_target=advantage + row['value'],
                           mc_return=monte_carlo)
                if legacy:
                    # Historical selected-action positive service-credit target.
                    future = [(step, c) for step, c in positive[key] if step >= row['step']]
                    target = min(1., sum(cfg.success_gamma ** (step - row['step']) * c for step, c in future))
                    row.update(success_target=target, success_mask=row['serve_id'] in closed or bool(future))
                else:
                    # Signed ALL-component return, not a candidate EV's success.
                    # Value is the saved pre-update rollout baseline, never a
                    # current Critic output or normalized PPO advantage.
                    row.update(utility_target=(monte_carlo - row['value']) / cfg.utility_scale,
                               utility_mask=bool(episode_complete or row['serve_id'] in closed))
                following, next_adv, next_mc = row, advantage, monte_carlo

    def batch(self, indices, device):
        rows = [self.rows[int(i)] for i in indices]
        tensor = lambda x, dtype=torch.float32: torch.as_tensor(np.asarray(x), device=device, dtype=dtype)
        result = dict(states=tensor(np.stack([np.r_[r['own'], self.graphs[r['graph_id']]] for r in rows])))
        for name, dtype in (('candidates', torch.float32), ('mask', torch.bool),
            ('global_state', torch.float32), ('context', torch.float32), ('action', torch.long),
            ('old_log_prob', torch.float32), ('advantage', torch.float32), ('return_target', torch.float32),
            ('mc_return', torch.float32)):
            result[name] = tensor([r[name] for r in rows], dtype)
        for prefix in ('success', 'utility'):
            if prefix + '_target' in rows[0]:
                result[prefix + '_target'] = tensor([r[prefix + '_target'] for r in rows])
                result[prefix + '_mask'] = tensor([r[prefix + '_mask'] for r in rows], torch.bool)
        return result


def collect(agent, cfg, episode, buffer=None, *, greedy=False, seed=None):
    buffer = Buffer() if buffer is None else buffer
    first = len(buffer)
    scenario = cfg.seed + episode - 1 if seed is None else int(seed)
    engine = Engine(scenario, cfg.max_steps, cfg.reward)
    started = time.perf_counter(); decisions = stays = 0
    while True:
        prepared = engine.prepare(agent, greedy=greedy)
        buffer.add(prepared, engine.step, episode)
        decisions += len(prepared.selected); stays += sum(int(a) == 0 for a in prepared.selected)
        if engine.execute(prepared):
            break
    # This loop only exits at the declared finite horizon or physical terminal.
    # An open Serve here has an observed finite-episode return, NOT a failed EV.
    buffer.finish(first, engine.ledger.rows, engine.closed_phases, engine.step, cfg, episode_complete=True)
    final, initial = engine.current, engine.initial
    actual = engine.business_events
    successes = [e for e in actual if e['kind'] == 'success']
    failures = [e for e in actual if e['kind'] == 'failure']
    if len(successes) != final['success_count'] - initial['success_count'] or len(failures) != final['failure_count'] - initial['failure_count']:
        raise RuntimeError('Provider-neutral business ledger lost an EV outcome')
    booked_margin = sum(e['order_margin'] for e in successes)
    margin_change = final['total_ev_charging_profit'] - initial['total_ev_charging_profit']
    if abs(booked_margin - margin_change) > 1e-7:
        raise RuntimeError('Provider-neutral EV order margins do not reconcile')
    credits = engine.ledger.rows
    reward = sum(e['reward'] for e in credits)
    buffer_reward = sum(r['undiscounted_reward'] for r in buffer.rows[first:])
    if abs(reward - buffer_reward) > 1e-8:
        raise RuntimeError('PPO did not receive every local credit exactly once')
    operating = engine.ledger.cost_by_kind
    operating_total = sum(operating.values())
    routed_cost = sum(e['operating_cost'] for e in credits)
    if abs(routed_cost + engine.ledger.unassigned_cost - operating_total) > 1e-8:
        raise RuntimeError('Operating cost duplicated/lost')
    contributions = [e for e in credits if e['kind'] == 'service']
    row = dict(episode=episode, scenario_seed=scenario, steps=engine.step, **final,
        initial_success_count=initial['success_count'], initial_failure_count=initial['failure_count'],
        episode_local_reward=reward, local_return_per_mcs=reward / len(engine.world.MCSs),
        service_reward=sum(e['service_reward'] for e in credits), failure_reward=sum(e['failure_reward'] for e in credits),
        economic_reward=sum(e['economic_reward'] for e in credits), wait_reward=sum(e['wait_reward'] for e in credits),
        safety_reward=sum(e['safety_auxiliary'] for e in credits),
        service_credit=sum(e['service_credit'] for e in credits), failure_credit=sum(e['failure_credit'] for e in credits),
        hypothetical_order_margin_delta=sum(e['order_margin_delta'] for e in credits),
        routed_operating_cost=routed_cost, unassigned_operating_cost=engine.ledger.unassigned_cost,
        actual_operating_cost=operating_total, actual_new_order_margin=booked_margin,
        mcs_success_events=sum(e['provider_type'] == 'MCS' for e in successes),
        fcs_success_events=sum(e['provider_type'] == 'FCS' for e in successes),
        contribution_events=len(contributions),
        indirect_fcs_credit_events=sum('FCS' in e['detail']['added_providers'] for e in contributions),
        indirect_fcs_risk_credit=sum(sum(p for p, provider in zip(e['detail']['gain_risks'], e['detail']['added_providers']) if provider == 'FCS') for e in contributions),
        low_decisions=decisions, stay_fraction=stays / max(decisions, 1),
        reward_reconcile_error=reward - buffer_reward, margin_reconcile_error=booked_margin - margin_change,
        rollout_seconds=time.perf_counter() - started)
    if objective(cfg) == LEGACY_OBJECTIVE:
        row.update(success_observed=sum(r['success_mask'] for r in buffer.rows[first:]),
                   success_positive=sum(r['success_mask'] and r['success_target'] > 0 for r in buffer.rows[first:]))
    else:
        targets = [r['utility_target'] for r in buffer.rows[first:] if r['utility_mask']]
        row.update(utility_observed=len(targets), utility_positive=sum(t > 0 for t in targets),
                   utility_negative=sum(t < 0 for t in targets),
                   utility_target_mean=float(np.mean(targets)) if targets else 0.,
                   utility_target_std=float(np.std(targets)) if targets else 0.)
    return row, buffer, credits, actual
