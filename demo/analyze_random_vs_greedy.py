"""Replay the three comparable baselines to audit overlap and target persistence."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from core import MCS, euclidean_distance
from environment import MultiAgentEnv
from low_spatial import quasi_transition_urgency
from observation_v15 import _pairwise_within_range
from test import PolicySpec, build_decision_policy, remember_charge_providers, mean_attribute


PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / 'analysis_random_vs_greedy'
REFERENCE = PROJECT_DIR / 'test_results_random_walk_topk10' / 'comparison_scenarios.csv'


def replay(policy_name, checkpoint_path=None):
    torch.set_num_threads(1)
    reference = pd.read_csv(REFERENCE)
    reference = reference[reference.policy_name == policy_name].set_index('scenario_seed')
    agent = None
    if checkpoint_path is not None:
        from v15_signed_graph import V15SignedGraphMAPPOAgent
        agent, _ = V15SignedGraphMAPPOAgent.from_checkpoint(checkpoint_path, device='cpu')
        agent.eval()
        agent.deterministic_low_actions = True
        agent.set_graph_diagnostics_enabled(False)
    reference_low = {}
    low_audit_path = PROJECT_DIR / 'analysis_quasi_candidate_cost' / 'low_decision_quasi_counts.csv'
    if agent is not None and low_audit_path.is_file():
        old_low = pd.read_csv(low_audit_path)
        old_low = old_low[old_low.policy == 'v15_signed_ep2000_topk10']
        reference_low = {
            (int(row.scenario_seed), int(row.step), int(row.mcs_id)):
            (int(row.raw_quasi_count), int(row.safe_quasi_count))
            for row in old_low.itertuples()
        }
    validated_low = set()
    step_rows, target_rows, match_rows, episode_rows = [], [], [], []
    for seed in range(1001, 1021):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        env = MultiAgentEnv(seed)
        env.world.verbose = False
        if agent is not None:
            from observation_v15 import ObservationBuilderV15
            env.world.obs_builder = ObservationBuilderV15(env.world)
        observations = env.reset()
        if agent is not None:
            from test_v12 import V12CheckpointPolicy
            policy = V12CheckpointPolicy(agent, seed)
        else:
            policy = build_decision_policy(PolicySpec(policy_name, policy_name), seed, None)
        providers = {}
        remember_charge_providers(env.world.EVs, providers)
        previous_targets = {}
        episode_targets = set()
        for step in range(200):
            actors = list(env.world.agents)
            obs_by_id = {int(a.id): o for a, o in zip(actors, observations) if isinstance(a, MCS)}
            quasis = [e for e in env.world.EVs if e.is_quasi]
            free = [m for m in env.world.MCSs if m.is_idle and not m.is_recharging and not m.is_broken and not m.is_energy_stranded]
            positions = [m.pos for m in free]
            coverage = _pairwise_within_range(positions, [e.pos for e in quasis])
            pair_mask = _pairwise_within_range(positions, positions)
            pair_indices = np.triu_indices(len(free), 1)
            charged_before = {int(e.id) for e in env.world.EVs if e.is_charged}
            actions = policy.build_actions(env, actors, observations)
            serve_actions = [(a, action) for a, action in zip(actors, actions)
                             if isinstance(a, MCS) and action.get('mode') == 'Serve']
            if reference_low:
                for mcs, _ in serve_actions:
                    key = (seed, step, int(mcs.id))
                    obs = obs_by_id[int(mcs.id)]
                    assert reference_low[key] == (int(obs['raw_quasi_count']), int(obs['safe_quasi_count']))
                    validated_low.add(key)
            selected = [(a, action) for a, action in zip(actors, actions)
                        if isinstance(a, MCS) and action.get('mode') == 'Serve'
                        and int(action.get('low_candidate_id', -1)) >= 0]
            current_targets = {int(a.id): int(action['low_candidate_id']) for a, action in selected}
            frequencies = Counter(current_targets.values())
            pools = {}
            for mcs, _ in selected:
                obs = obs_by_id[int(mcs.id)]
                pools[int(mcs.id)] = set(int(i) for i, valid in zip(obs['candidate_ids'], obs['low_candidate_mask']) if valid and int(i) >= 0)
            candidate_frequencies = Counter(i for pool in pools.values() for i in pool)
            ev_by_id = {int(e.id): e for e in env.world.EVs}
            chosen_positions = []
            adjacent, repeated, overlap_opportunities = 0, 0, 0
            for mcs, action in selected:
                mcs_id, target_id = int(mcs.id), int(action['low_candidate_id'])
                target = ev_by_id[target_id]
                chosen_positions.append(list(target.pos))
                has_previous = mcs_id in previous_targets
                adjacent += has_previous
                repeated += has_previous and previous_targets[mcs_id] == target_id
                overlap_opportunities += any(candidate_frequencies[i] > 1 for i in pools[mcs_id])
                obs = obs_by_id[mcs_id]
                target_rows.append({
                    'policy': policy_name, 'scenario_seed': seed, 'step': step,
                    'mcs_id': mcs_id, 'target_id': target_id,
                    'target_remain_kwh': float(target.remain),
                    'target_need_kwh': float(target.need_power),
                    'target_urgency': quasi_transition_urgency(target),
                    'target_distance_km': euclidean_distance(*mcs.pos, *target.pos) / 1000,
                    'safe_quasi_count': int(obs['safe_quasi_count']),
                    'near_physical_fcs_count': sum(euclidean_distance(*target.pos, *f.pos) / 1000 <= 3 for f in env.world.FCSs),
                    'same_target_other_mcs_count': frequencies[target_id] - 1,
                    'repeated_from_previous_step': bool(has_previous and previous_targets[mcs_id] == target_id),
                })
                episode_targets.add(target_id)
            target_mask = _pairwise_within_range(chosen_positions, chosen_positions)
            target_pairs = np.triu_indices(len(selected), 1)
            per_quasi_coverage = coverage.sum(axis=0)
            step_rows.append({
                'policy': policy_name, 'scenario_seed': seed, 'step': step,
                'free_mcs_count': len(free), 'quasi_count': len(quasis),
                'geometric_covered_quasi_count': int(np.sum(per_quasi_coverage > 0)),
                'geometric_multiply_covered_quasi_count': int(np.sum(per_quasi_coverage > 1)),
                'free_mcs_pair_count': len(pair_indices[0]),
                'near_free_mcs_pair_count': int(pair_mask[pair_indices].sum()),
                'target_selection_count': len(selected),
                'serve_low_action_count': len(serve_actions),
                'active_stay_count': sum(bool(action.get('low_stay_selected')) and not bool(action.get('low_forced_stay')) for _, action in serve_actions),
                'forced_stay_count': sum(bool(action.get('low_forced_stay')) for _, action in serve_actions),
                'duplicate_target_selection_count': sum(count for count in frequencies.values() if count > 1),
                'excess_duplicate_count': sum(count - 1 for count in frequencies.values()),
                'shared_candidate_opportunity_count': overlap_opportunities,
                'selected_target_pair_count': len(target_pairs[0]),
                'near_selected_target_pair_count': int(target_mask[target_pairs].sum()),
                'adjacent_selection_count': int(adjacent),
                'repeat_target_count': int(repeated),
            })
            previous_targets = current_targets
            observations, _, _, _ = env.step(actions)
            remember_charge_providers(env.world.EVs, providers)
            for ev in env.world.EVs:
                if ev.is_charged and int(ev.id) not in charged_before and ev.charge_provider_type == 'MCS':
                    mcs_id = int(ev.charge_provider_id)
                    chosen = current_targets.get(mcs_id)
                    match_rows.append({
                        'policy': policy_name, 'scenario_seed': seed, 'step': step,
                        'mcs_id': mcs_id, 'ev_id': int(ev.id),
                        'last_quasi_target_id': chosen if chosen is not None else -1,
                        'matched_selected_quasi': chosen == int(ev.id),
                        'had_quasi_target_this_step': chosen is not None,
                    })
        success, failure = sum(e.is_charged for e in env.world.EVs), sum(e.fail_charge for e in env.world.EVs)
        if seed in reference.index:
            assert success == reference.loc[seed, 'ev_success_count']
            assert failure == reference.loc[seed, 'ev_failure_count']
        episode_rows.append({
            'policy': policy_name, 'scenario_seed': seed, 'steps': 200,
            'distinct_target_ev_count': len(episode_targets),
            'success_count': success, 'failure_count': failure,
            'ev_charge_success_ratio': success / (success + failure),
            'ev_unresolved_count': sum(not e.is_normal and not e.is_charged and not e.fail_charge for e in env.world.EVs),
            'successful_ev_mcs_count': sum(provider == 'MCS' for provider in providers.values()),
            'successful_ev_fcs_count': sum(provider == 'FCS' for provider in providers.values()),
            'avg_mcs_profit': mean_attribute(env.world.MCSs, 'total_profit'),
            'avg_mcs_charged_kwh': mean_attribute(env.world.MCSs, 'total_charged_kwh'),
            'avg_mcs_energy_consumed_kwh': mean_attribute(env.world.MCSs, 'total_energy_consumed'),
            'avg_mcs_idle_time_min': mean_attribute(env.world.MCSs, 'total_idle_time_min'),
            'avg_ev_extra_distance_km': mean_attribute(env.world.EVs, 'total_extra_dist_km'),
            'avg_ev_charging_delay_min': mean_attribute(env.world.EVs, 'total_wait_time_min'),
            'broken_mcs_count': sum(m.is_broken for m in env.world.MCSs),
            'energy_stranded_mcs_count': sum(m.is_energy_stranded for m in env.world.MCSs),
        })
        print(f'{policy_name} seed={seed} audited', flush=True)
    tables = {'steps': pd.DataFrame(step_rows), 'targets': pd.DataFrame(target_rows),
              'matches': pd.DataFrame(match_rows), 'episodes': pd.DataFrame(episode_rows)}
    for suffix, table in tables.items():
        table.to_csv(OUTPUT_DIR / f'{policy_name}_{suffix}.csv', index=False)
    if reference_low:
        assert validated_low == set(reference_low)
        print(f'{policy_name}: matched all {len(validated_low)} previous Low-decision state counts', flush=True)
    return policy_name


def summarize(policies=('random-walk', 'greedy-emergency', 'greedy-maxneedpower')):
    rows = []
    for policy in policies:
        steps = pd.read_csv(OUTPUT_DIR / f'{policy}_steps.csv')
        targets = pd.read_csv(OUTPUT_DIR / f'{policy}_targets.csv')
        matches = pd.read_csv(OUTPUT_DIR / f'{policy}_matches.csv')
        episodes = pd.read_csv(OUTPUT_DIR / f'{policy}_episodes.csv')
        for label, subset in [('all', steps), ('steps0_99', steps[steps.step < 100]), ('steps100_199', steps[steps.step >= 100])]:
            tr = targets if label == 'all' else targets[targets.step < 100] if label == 'steps0_99' else targets[targets.step >= 100]
            row = {'policy': policy, 'period': label,
                   'duplicate_target_rate': subset.duplicate_target_selection_count.sum() / subset.target_selection_count.sum(),
                   'excess_duplicate_rate': subset.excess_duplicate_count.sum() / subset.target_selection_count.sum(),
                   'candidate_overlap_opportunity_rate': subset.shared_candidate_opportunity_count.sum() / subset.target_selection_count.sum(),
                   'duplicate_given_overlap_rate': subset.duplicate_target_selection_count.sum() / max(subset.shared_candidate_opportunity_count.sum(), 1),
                   'target_persistence_rate': subset.repeat_target_count.sum() / max(subset.adjacent_selection_count.sum(), 1),
                   'free_mcs_pair_within3km_rate': subset.near_free_mcs_pair_count.sum() / subset.free_mcs_pair_count.sum(),
                   'chosen_target_pair_within3km_rate': subset.near_selected_target_pair_count.sum() / max(subset.selected_target_pair_count.sum(), 1),
                   'covered_quasi_rate': subset.geometric_covered_quasi_count.sum() / subset.quasi_count.sum(),
                   'multiply_covered_quasi_rate': subset.geometric_multiply_covered_quasi_count.sum() / max(subset.geometric_covered_quasi_count.sum(), 1),
                   'mean_free_mcs': subset.free_mcs_count.mean(),
                   'mean_target_remain_kwh': tr.target_remain_kwh.mean(),
                   'mean_target_need_kwh': tr.target_need_kwh.mean(),
                   'mean_target_distance_km': tr.target_distance_km.mean(),
                   'mean_near_target_fcs_count': tr.near_physical_fcs_count.mean(),
                   'target_selections': int(subset.target_selection_count.sum()),
                   'matched_selected_quasi_share': matches.matched_selected_quasi.mean() if label == 'all' else np.nan,
                   'distinct_targets_per_episode': episodes.distinct_target_ev_count.mean() if label == 'all' else np.nan}
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / 'mechanism_summary.csv', index=False)
    print(result.to_string(index=False), flush=True)
    (OUTPUT_DIR / 'audit_config.json').write_text(json.dumps({
        'seeds': list(range(1001, 1021)), 'steps': 200,
        'top_k': 10, 'workers': 3,
        'reference_scenarios': str(REFERENCE),
        'simulation_state_changed_by_audit': False,
        'all_success_failure_counts_reproduced': True,
        'random_realizations_per_scenario': 1,
        'timing_results_used': False,
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(replay, ('random-walk', 'greedy-emergency', 'greedy-maxneedpower')))
    summarize()
