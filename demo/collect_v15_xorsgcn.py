"""Dedicated fixed-High collector; no frozen-High training or legacy audits."""
from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from collections.abc import Mapping

import numpy as np

from core import MCS, EV
from matching import RechargeMatcher
from metrics_v15_xorsgcn import episode_business_metrics
from observation import MCS_STAY_CANDIDATE_ID
from observation_v15_xorsgcn import XorTrainingObservationBuilder
from reward_v14 import V14OutcomeRewardBuilder
from rollout_v15_xorsgcn import SuccessEvent, XorSGCNRolloutBuffer, build_success_targets
from serve_history_v15 import FixedHighPhase, advance_phase, phase_end_reason, phases_for_readout
from train import disable_ppo_dropout, iev_track_action, select_fixed_threshold_high_actions
from world import World


class XorSGCNEnv:
    """Same simulator step ordering, but observations are MCS-keyed only."""

    def __init__(self, seed=42):
        self.world = World(seed, verbose=False)
        self.world.reward_builder = V14OutcomeRewardBuilder()
        self.world.obs_builder = XorTrainingObservationBuilder(self.world)
        self.decision_steps = {}
        self.success_events = []

    def observations(self):
        return {m: self.world.obs_builder.obs_mcs(m)
                for m in self.world.agents if isinstance(m, MCS)}

    def reset(self):
        self.world.reset_world()
        self.world.obs_builder.invalidate()
        self.decision_steps.clear()
        self.success_events.clear()
        self.world.match_and_get_neibor()
        return self.observations()

    def step(self, actions):
        step = int(self.world.current_step)
        for action in actions:
            decision = int(action.get('low_decision_id', -1))
            if decision >= 0:
                self.decision_steps.setdefault(decision, step)
        self.world.update(actions)
        self.world.step_finish()
        self.world.match_and_get_neibor()
        observations = self.observations()
        self.world.mix_get_reward_n()
        for record in self.world.last_low_event_records:
            if record['kind'] == 'mcs_success' and int(record['low_decision_id']) >= 0:
                self.success_events.append(SuccessEvent(int(record['low_decision_id']), step,
                    int(record['ev_id']), float(record['success_credit'])))
        return observations


class LazyMCSObservations(Mapping):
    """Freeze acting keys, materialize features only after phase synchronization."""
    def __init__(self, world):
        self.builder = world.obs_builder
        self.actors = tuple(m for m in world.agents if isinstance(m, MCS))

    def __iter__(self):
        return iter(self.actors)

    def __len__(self):
        return len(self.actors)

    def __getitem__(self, actor):
        if actor not in self.actors:
            raise KeyError(actor)
        return self.builder.obs_mcs(actor)


class OptimizedXorSGCNEnv(XorSGCNEnv):
    def __init__(self, seed=42):
        super().__init__(seed)
        from node_features_v15 import OptimizedObservationBuilder
        self.world.obs_builder = OptimizedObservationBuilder(self.world)

    def observations(self):
        return LazyMCSObservations(self.world)


@dataclass
class FixedHighSummary:
    """Counts only. No High state tensors, returns or optimization samples."""
    option_count: int = 0

    def __len__(self):
        return self.option_count


def collect_episode(agent, args, episode, *, environment_class=None):
    """Preserve Low option IDs, durations, terminations and truncated bootstrap.

    Frozen-High boundary reward/audit is deliberately not collected: it never
    enters Low PPO. Physical High decisions and Serve boundaries are unchanged.
    """
    disable_ppo_dropout(agent)
    seed = int(args.seed + episode - 1)
    if environment_class is None:
        environment_class = (OptimizedXorSGCNEnv if getattr(agent, 'node_features', 'legacy')
                             == 'optimized' else XorSGCNEnv)
    env = environment_class(seed)
    observations = env.reset()
    world = env.world
    low = XorSGCNRolloutBuffer(args.low_gamma, args.low_gae_lambda,
        share_low_graph_snapshots=True, low_self_state_shared_prefix_dim=1)
    high = FixedHighSummary()
    phases = {}
    matcher = RechargeMatcher()
    ev_by_id = {e.id: e for e in world.EVs}
    next_high = next_low = 1
    low_reward = low_step = low_event = 0.
    counts = Counter()

    def values(mcss, obs_by_mcs, global_state):
        if not mcss:
            return {}
        obs = [obs_by_mcs[m] for m in mcss]
        result = agent.get_low_values_batch(
            np.stack([global_state] * len(mcss)),
            np.stack([o['low_self_state'] for o in obs]),
            np.stack([o['low_candidates'] for o in obs]),
            np.stack([o['low_candidate_mask'] for o in obs]))
        return {m.id: float(v) for m, v in zip(mcss, result)}

    for index in range(args.max_steps):
        actors = list(world.agents)
        mcss = [m for m in actors if isinstance(m, MCS)]
        boundary = [m for m in mcss if m.id not in phases]
        optimized = hasattr(world.obs_builder, 'set_decision_context')
        actions = select_fixed_threshold_high_actions(boundary,
            [world.obs_builder.high_context(m) if optimized else observations[m]
             for m in boundary], args.fixed_high_recharge_threshold_kwh)
        for mcs, action in zip(boundary, actions):
            phases[mcs.id] = FixedHighPhase(episode * 1_000_000 + next_high, action['mode'])
            next_high += 1
            high.option_count += 1
            counts[action['mode']] += 1
        if optimized:
            world.obs_builder.set_decision_context(phases)
        global_state = world.obs_builder.global_state()
        serving = [m for m in mcss if phases[m.id].mode == 'Serve']
        choices = agent.select_low_actions_batch([observations[m] for m in serving])
        choices = {m.id: a for m, a in zip(serving, choices)}
        estimates = values(serving, observations, global_state)
        requests = [m for m in mcss if phases[m.id].mode == 'Recharge']
        results = matcher.match_all(requests, world.FCSs)
        matched = {int(r['mcs_id']) for r in results if r.get('success')}
        for mcs_id in matched:
            phases[mcs_id].recharge_matched = True
        counts['recharge_matches'] += len(matched)
        actions = []
        for actor in actors:
            if isinstance(actor, EV):
                actions.append(iev_track_action(actor))
                continue
            phase, obs = phases[actor.id], observations[actor]
            if phase.mode == 'Recharge':
                actions.append({'mode': 'Recharge' if actor.id in matched else 'Wait',
                    'requested_mode': 'Recharge', 'recharge_matched': actor.id in matched,
                    'high_action_mask': obs['high_action_mask'].tolist(),
                    'high_option_id': phase.option_id,
                    'target_pos': list(actor.current_target_pos if actor.id in matched else actor.pos)})
                continue
            action = choices[actor.id]
            candidate_id = int(obs['candidate_ids'][int(action['low_action'])])
            stay = candidate_id == MCS_STAY_CANDIDATE_ID
            has_candidate = bool(obs['quasi_candidate_count'])
            phase.no_candidate_replans = 0 if has_candidate else phase.no_candidate_replans + 1
            decision = episode * 1_000_000 + next_low
            next_low += 1
            low.start_option(decision, phase.option_id, actor.id, obs, action,
                             global_state, estimates[actor.id])
            actions.append({'mode': 'Serve', 'requested_mode': 'Serve', 'recharge_matched': False,
                'high_action_mask': obs['high_action_mask'].tolist(),
                'target_pos': list(actor.pos if stay else ev_by_id[candidate_id].pos),
                'low_decision_id': decision, 'serve_option_id': phase.option_id,
                'high_option_id': phase.option_id, 'low_candidate_id': candidate_id,
                'low_stay_selected': stay, 'low_forced_stay': stay and not has_candidate,
                'has_quasi_candidate': has_candidate, 'low_candidate_priority_reward': 0.})
        observations = env.step(actions)
        rewards = dict(world.last_low_reward_by_decision)
        low.add_step_rewards(rewards)
        low_reward += sum(rewards.values())
        low_step += sum(c['low_step_weighted'] for c in world.last_mcs_reward_components.values())
        low_event += sum(c['low_event_weighted'] for c in world.last_mcs_reward_components.values())
        by_id = {m.id: m for m in world.MCSs}
        terminal = {m.id for m in world.MCSs if m.is_broken or m.is_energy_stranded}
        for mcs_id, phase in phases.items():
            advance_phase(phase, by_id[mcs_id])
        if optimized:
            world.obs_builder.set_decision_context(phases)
        truncated = index + 1 >= args.max_steps
        if truncated or world.get_done():
            if optimized:
                # A boundary reached exactly at the time limit must not feed an
                # expired Serve age into V(s_next). Normal next-step inference
                # would close it and start with zero history. Keep actual
                # rollout phases/labels untouched for truncation accounting.
                recharge_only_ids = {key for key, phase in phases.items()
                    if phase.mode == 'Serve' and by_id[key].is_idle
                    and world.obs_builder.high_context(by_id[key])['high_recharge_only']}
                world.obs_builder.set_decision_context(phases_for_readout(phases, by_id,
                    max_serve_steps=args.max_serve_option_steps,
                    max_no_candidate_replans=args.max_no_candidate_low_replans,
                    recharge_only_ids=recharge_only_ids))
            bootstrap_ids = low.bootstrap_mcs_ids() - terminal
            bootstrap_mcs = [m for m in world.MCSs if m.id in bootstrap_ids]
            bootstrap_obs = {m: world.obs_builder.obs_mcs(m) for m in bootstrap_mcs}
            estimates = values(bootstrap_mcs, bootstrap_obs, world.obs_builder.global_state())
            low.close_options((), next_values=estimates, terminal_ids=terminal,
                              close_all=True, truncated=truncated)
            break
        low.close_options({m.id for m in observations}, terminal_ids=terminal)
        reasons = {}
        for mcs_id, phase in phases.items():
            mcs = by_id[mcs_id]
            reason = phase_end_reason(phase, mcs,
                max_serve_steps=args.max_serve_option_steps,
                max_no_candidate_replans=args.max_no_candidate_low_replans)
            if reason is None and phase.mode == 'Serve' and mcs.is_idle:
                obs = (world.obs_builder.high_context(mcs) if optimized
                       else world.obs_builder.obs_mcs(mcs))
                reason = phase_end_reason(phase, mcs,
                    max_serve_steps=args.max_serve_option_steps,
                    max_no_candidate_replans=args.max_no_candidate_low_replans,
                    recharge_only=obs['high_recharge_only'])
            if reason is not None:
                reasons[mcs_id] = reason
        closing_serve = [m for m in reasons if phases[m].mode == 'Serve']
        low.close_options(closing_serve, terminal_ids=terminal)
        for mcs_id, reason in reasons.items():
            if phases[mcs_id].mode == 'Serve':
                low.terminate_serve_options([phases[mcs_id].option_id], reason)
            del phases[mcs_id]

    low.compute_returns_and_advantages()
    low.success_targets = build_success_targets(low.transitions, env.decision_steps,
        env.success_events, agent.loss_config.success_gamma)
    labels = list(low.success_targets.values())
    steps = index + 1
    denominator = max(steps * len(world.MCSs), 1)
    row = {
        'episode': episode, 'scenario_seed': seed, 'steps': steps,
        'time_limit_truncated': bool(truncated),
        'avg_low_reward': low_reward / denominator,
        'total_low_episode_reward': low_reward,
        'low_episode_return_per_mcs': low_reward / max(len(world.MCSs), 1),
        'avg_low_step_reward': low_step / denominator,
        'avg_low_event_reward': low_event / denominator,
        **episode_business_metrics(world),
        'unresolved_count': sum(e.need_charge and not e.is_charged and not e.fail_charge for e in world.EVs),
        'avg_mcs_profit': sum(m.total_profit for m in world.MCSs) / max(len(world.MCSs), 1),
        'avg_mcs_cost': sum(m.total_cost for m in world.MCSs) / max(len(world.MCSs), 1),
        'high_option_count': high.option_count, 'low_option_count': len(low),
        'high_serve_count': counts['Serve'], 'high_recharge_count': counts['Recharge'],
        'recharge_match_count': counts['recharge_matches'],
        'low_stay_selection_count': sum(t.stay_selected for t in low.transitions),
        'success_target_observed_count': sum(t.observed for t in labels),
        'success_target_censored_count': sum(not t.observed for t in labels),
        'success_target_positive_count': sum(t.observed and t.value > 0 for t in labels),
        'success_target_mean_observed': sum(t.value for t in labels if t.observed) / max(sum(t.observed for t in labels), 1),
        'success_target_mcs_event_count': len(env.success_events),
        'graph_snapshot_build_count': world.obs_builder.graph_builder.build_count,
        'mcs_observation_build_count': world.obs_builder.observation_build_count,
    }
    return row, high, low
