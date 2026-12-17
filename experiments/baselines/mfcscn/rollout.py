"""Per-decision forecast observations; identical local credit routing and Serve GAE."""
import time
import numpy as np
import torch
from . import bootstrap
from .environment.local import TrainingEngine
from experiments.baselines.nodeonly.rollout import Buffer as LocalGAE
from po_ppo import require_ppo_only


class Buffer(LocalGAE):
    def __init__(self):
        self.rows = []

    def add(self, prepared, step, episode):
        for i, obs in enumerate(prepared.observations):
            action = prepared.actions[prepared.action_indices[i]]
            self.rows.append(dict(
                states=obs['low_self_state'].copy(),
                candidates=obs['low_candidates'].copy(),
                mask=obs['low_candidate_mask'].copy(),
                global_state=prepared.global_state.copy(), context=prepared.context.copy(),
                action=prepared.selected[i], old_log_prob=prepared.log_probs[i], value=prepared.values[i],
                mcs_id=prepared.mcs_ids[i], step=step, episode=episode,
                decision_id=int(action['low_decision_id']), serve_id=int(action['serve_option_id'])))

    def batch(self, indices, device):
        rows = [self.rows[int(i)] for i in indices]
        if not rows:
            raise ValueError('Empty forecast batch')
        result = {}
        for key, dtype in (('states', torch.float32), ('candidates', torch.float32),
            ('mask', torch.bool), ('global_state', torch.float32), ('context', torch.float32),
            ('action', torch.long), ('old_log_prob', torch.float32), ('advantage', torch.float32),
            ('return_target', torch.float32), ('mc_return', torch.float32)):
            result[key] = torch.as_tensor(np.asarray([r[key] for r in rows]), device=device, dtype=dtype)
        return result


def collect(agent, cfg, episode, buffer=None, *, greedy=False, seed=None):
    require_ppo_only(cfg)
    buffer = Buffer() if buffer is None else buffer
    first = len(buffer)
    scenario = cfg.seed + episode - 1 if seed is None else int(seed)
    engine = TrainingEngine(scenario, cfg.max_steps, cfg.reward, agent.forecaster)
    started = time.perf_counter(); decisions = stays = 0
    while True:
        prepared = engine.prepare(agent, greedy=greedy)
        buffer.add(prepared, engine.step, episode)
        decisions += len(prepared.selected); stays += sum(int(a) == 0 for a in prepared.selected)
        if engine.execute(prepared):
            break
    buffer.finish(first, engine.ledger.rows, engine.closed_phases, engine.step, cfg)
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
    operating_total = sum(engine.ledger.cost_by_kind.values())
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
        rollout_seconds=time.perf_counter() - started,
        **engine.world.obs_builder.forecast.errors.metrics())
    return row, buffer, credits, actual
