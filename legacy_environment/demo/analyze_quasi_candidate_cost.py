"""Audit local quasi counts and benchmark v15 candidate sizes on paired snapshots.

Does not change the saved simulator configuration or remove Top-K in a policy
rollout. Candidate alternatives are constructed only for timing on frozen
states; safety filtering, graph edges and trained weights are preserved.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import pandas as pd
import torch

import observation as observation_module
from config import COMM_RANGE, NUM_EV, TOP_K_MCS_CANDIDATES
from core import MCS
from environment import MultiAgentEnv
from global_signed_graph_v15 import gather_policy_nodes
from greedy_maxneedpower import GreedyMaxNeedPowerPolicy
from observation_v15 import ObservationBuilderV15, _pairwise_within_range
from test_actor import CheckpointLowAblationPolicy
from v15_signed_graph import V15SignedGraphMAPPOAgent


PROJECT_DIR = Path(__file__).resolve().parent.parent


@contextmanager
def candidate_capacity(size):
    original = observation_module.TOP_K_MCS_CANDIDATES
    observation_module.TOP_K_MCS_CANDIDATES = int(size)
    try:
        yield
    finally:
        observation_module.TOP_K_MCS_CANDIDATES = original


class RecordLowMixin:
    def build_actions(self, env, acting_agents, observations):
        self.last_low_observations = []
        for actor, obs in zip(acting_agents, observations):
            if isinstance(actor, MCS):
                obs['_audit_mcs_id'] = int(actor.id)
        return super().build_actions(env, acting_agents, observations)

    def _select_low_actions(self, observations):
        self.last_low_observations = list(observations)
        return super()._select_low_actions(observations)


class RecordedGreedy(RecordLowMixin, GreedyMaxNeedPowerPolicy):
    pass


class RecordedV15(RecordLowMixin, CheckpointLowAblationPolicy):
    pass


def distribution_stats(values):
    a = np.asarray(values, dtype=float)
    return {
        'sample_count': int(len(a)), 'mean': float(a.mean()),
        'min': float(a.min()), 'p05': float(np.percentile(a, 5)),
        'p25': float(np.percentile(a, 25)), 'median': float(np.median(a)),
        'p75': float(np.percentile(a, 75)), 'p90': float(np.percentile(a, 90)),
        'p95': float(np.percentile(a, 95)), 'p99': float(np.percentile(a, 99)),
        'max': float(a.max()), 'zero_share': float(np.mean(a == 0)),
        'over4_share': float(np.mean(a > 4)),
        'over9_share': float(np.mean(a > 9)),
        'over19_share': float(np.mean(a > 19)),
    }


def collect_snapshot_variants(env, observations, seed, step):
    mcs_by_id = {int(m.id): m for m in env.world.MCSs}
    mcss = [mcs_by_id[int(o['_audit_mcs_id'])] for o in observations]
    safe_max = max(int(o['safe_quasi_count']) for o in observations)
    capacities = {'topk5': 5, 'topk10': 10,
                  'all_batch_padding': safe_max + 1,
                  'all_fixed301': NUM_EV + 1}
    variants, build_rows = {}, []
    # Interleave ordering across snapshots to reduce first-case timing bias.
    modes = list(capacities)
    random.Random(seed + step).shuffle(modes)
    for mode in modes:
        samples = []
        with candidate_capacity(capacities[mode]):
            for _ in range(3):
                started = time.perf_counter_ns()
                rebuilt = [env.world.obs_builder.obs_mcs(m, env.world.FCSs) for m in mcss]
                samples.append((time.perf_counter_ns() - started) / 1e6)
        variants[mode] = rebuilt
        build_rows.append({
            'scenario_seed': seed, 'step': step, 'mode': mode,
            'batch_size': len(mcss), 'candidate_slots': capacities[mode],
            'max_safe_quasi': safe_max, 'stage': 'cached_graph_observation_build',
            'median_ms': float(np.median(samples)), 'mean_ms': float(np.mean(samples)),
        })
    for dynamic, fixed in zip(variants['all_batch_padding'], variants['all_fixed301']):
        dynamic_ids = dynamic['candidate_ids'][dynamic['low_candidate_mask']]
        fixed_ids = fixed['candidate_ids'][fixed['low_candidate_mask']]
        np.testing.assert_array_equal(dynamic_ids, fixed_ids)
        assert len(dynamic_ids) == 1 + int(dynamic['safe_quasi_count'])
    return {'seed': seed, 'step': step, 'variants': variants}, build_rows


def collect_rollouts(agent, seeds, max_steps):
    rows, low_rows, step_rows, snapshots, build_rows = [], [], [], [], []
    snapshot_seeds = set(seeds[::4])
    snapshot_steps = {0, 30, 60, 90, 120, 150, 180}
    for policy_name in ('greedy_topk10', 'v15_signed_ep2000_topk10'):
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            env = MultiAgentEnv(seed)
            env.world.verbose = False
            is_v15 = policy_name.startswith('v15')
            if is_v15:
                env.world.obs_builder = ObservationBuilderV15(env.world)
                policy = RecordedV15(agent, 'learned', seed, high_mode='threshold')
            else:
                policy = RecordedGreedy(seed)
            observations = env.reset()
            for step in range(max_steps):
                actors = list(env.world.agents)
                by_id = {int(a.id): o for a, o in zip(actors, observations) if isinstance(a, MCS)}
                quasis = [e for e in env.world.EVs if e.is_quasi]
                mcss = list(env.world.MCSs)
                geometric = _pairwise_within_range([m.pos for m in mcss], [e.pos for e in quasis]).sum(axis=1)
                for mcs, count in zip(mcss, geometric):
                    obs = by_id.get(int(mcs.id))
                    if obs is not None:
                        assert int(count) == int(obs['raw_quasi_count'])
                    rows.append({
                        'policy': policy_name, 'scenario_seed': seed, 'step': step,
                        'mcs_id': int(mcs.id), 'is_idle': bool(mcs.is_idle),
                        'is_recharging': bool(mcs.is_recharging), 'decision_ready': obs is not None,
                        'geometric_quasi_count': int(count),
                        'safe_quasi_count': int(obs['safe_quasi_count']) if obs is not None else np.nan,
                    })
                started = time.perf_counter_ns()
                actions = policy.build_actions(env, actors, observations)
                decision_ms = (time.perf_counter_ns() - started) / 1e6
                for obs in policy.last_low_observations:
                    low_rows.append({
                        'policy': policy_name, 'scenario_seed': seed, 'step': step,
                        'mcs_id': int(obs['_audit_mcs_id']),
                        'raw_quasi_count': int(obs['raw_quasi_count']),
                        'safe_quasi_count': int(obs['safe_quasi_count']),
                        'selected_quasi_count': int(obs['quasi_candidate_count']),
                        'topk_truncated_count': int(obs['topk_truncated_count']),
                    })
                if is_v15 and seed in snapshot_seeds and step in snapshot_steps and policy.last_low_observations:
                    snapshot, snapshot_build_rows = collect_snapshot_variants(env, policy.last_low_observations, seed, step)
                    snapshots.append(snapshot)
                    build_rows.extend(snapshot_build_rows)
                started = time.perf_counter_ns()
                observations, _, _, _ = env.step(actions)
                environment_ms = (time.perf_counter_ns() - started) / 1e6
                step_rows.append({'policy': policy_name, 'scenario_seed': seed, 'step': step,
                                  'decision_ms': decision_ms, 'environment_step_ms': environment_ms})
            if not is_v15 and max_steps == 200:
                reference_path = PROJECT_DIR / 'test_results_greedy_maxneedpower_topk10' / 'evaluation_scenarios.csv'
                if reference_path.is_file():
                    reference = pd.read_csv(reference_path).set_index('scenario_seed')
                    if seed in reference.index:
                        assert sum(e.is_charged for e in env.world.EVs) == reference.loc[seed, 'ev_success_count']
                        assert sum(e.fail_charge for e in env.world.EVs) == reference.loc[seed, 'ev_failure_count']
            print(f'{policy_name} seed={seed} finished snapshots={len(snapshots)}', flush=True)
    return pd.DataFrame(rows), pd.DataFrame(low_rows), pd.DataFrame(step_rows), snapshots, build_rows


@torch.inference_mode()
def benchmark_actor(agent, snapshots, repetitions):
    actor = agent.low_actor
    rows = []
    for snapshot in snapshots:
        variants = snapshot['variants']
        first = variants['topk10']
        states = torch.as_tensor(np.stack([o['low_self_state'] for o in first]), dtype=torch.float32)
        current, mcs_h, _, ev_h = actor.graph_encoder(states)
        batch = len(first)

        def time_case(fn, mode, stage, slots):
            for _ in range(5):
                fn()
            samples = []
            for _ in range(repetitions):
                started = time.perf_counter_ns()
                fn()
                samples.append((time.perf_counter_ns() - started) / 1e6)
            rows.append({
                'scenario_seed': snapshot['seed'], 'step': snapshot['step'],
                'mode': mode, 'batch_size': batch, 'candidate_slots': slots,
                'max_safe_quasi': max(int(o['safe_quasi_count']) for o in first),
                'stage': stage, 'median_ms': float(np.median(samples)),
                'mean_ms': float(np.mean(samples)),
            })

        time_case(lambda: actor.graph_encoder(states), 'shared_graph', 'graph_encoder', 0)
        modes = list(variants)
        random.Random(snapshot['seed'] + snapshot['step']).shuffle(modes)
        for mode in modes:
            observations = variants[mode]
            candidates = torch.as_tensor(np.stack([o['low_candidates'] for o in observations]), dtype=torch.float32)
            mask = torch.as_tensor(np.stack([o['low_candidate_mask'] for o in observations]), dtype=torch.bool)
            for observation in observations:
                np.testing.assert_array_equal(observation['low_self_state'][1:], first[0]['low_self_state'][1:])

            def head():
                own, target, relation = gather_policy_nodes(current, mcs_h, ev_h, candidates)
                relation_h = actor.relation_encoder(relation)
                logits = actor.scorer(torch.cat((own.unsqueeze(1).expand(-1, candidates.shape[1], -1), target, relation_h), dim=-1)).squeeze(-1)
                return torch.softmax(logits.masked_fill(~mask, torch.finfo(logits.dtype).min), dim=-1).argmax(dim=-1)

            def full_actor():
                return actor.distribution(states, candidates, mask).probs.argmax(dim=-1)

            np.testing.assert_array_equal(head().numpy(), full_actor().numpy())
            time_case(head, mode, 'candidate_head_cached_embeddings', candidates.shape[1])
            time_case(full_actor, mode, 'full_actor_prepacked_inputs', candidates.shape[1])
            time_case(lambda: agent.select_low_actions_batch(observations), mode,
                      'low_policy_including_input_packing', candidates.shape[1])
        print(f'benchmark seed={snapshot["seed"]} step={snapshot["step"]} batch={batch}', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(1001, 1021)))
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--repetitions', type=int, default=25)
    parser.add_argument('--checkpoint', type=Path, default=PROJECT_DIR / 'training_results_v15_outcome_reward' / 'model_episode_2000.pt')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_DIR / 'analysis_quasi_candidate_cost')
    args = parser.parse_args()
    if TOP_K_MCS_CANDIDATES != 10:
        raise ValueError('This paired audit expects the current Top-K=10 configuration')
    torch.set_num_threads(1)
    agent, metadata = V15SignedGraphMAPPOAgent.from_checkpoint(args.checkpoint, device='cpu')
    agent.eval()
    agent.deterministic_low_actions = True
    agent.set_graph_diagnostics_enabled(False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    counts, low_counts, step_times, snapshots, build_rows = collect_rollouts(agent, args.seeds, args.max_steps)
    counts.to_csv(args.output_dir / 'mcs_step_quasi_counts.csv', index=False)
    low_counts.to_csv(args.output_dir / 'low_decision_quasi_counts.csv', index=False)
    step_times.to_csv(args.output_dir / 'rollout_step_times.csv', index=False)
    summaries = []
    for policy in counts.policy.unique():
        all_rows = counts[counts.policy == policy]
        ready = all_rows[all_rows.decision_ready]
        low = low_counts[low_counts.policy == policy]
        for scope, table, column in [
            ('all_mcs_geometry', all_rows, 'geometric_quasi_count'),
            ('decision_ready_raw', ready, 'geometric_quasi_count'),
            ('decision_ready_safe', ready, 'safe_quasi_count'),
            ('serve_low_raw', low, 'raw_quasi_count'),
            ('serve_low_safe', low, 'safe_quasi_count'),
            ('serve_low_safe_nonzero', low[low.safe_quasi_count > 0], 'safe_quasi_count'),
        ]:
            summaries.append({'policy': policy, 'scope': scope, **distribution_stats(table[column])})
        for left, right in [(0, 49), (50, 99), (100, 149), (150, 199)]:
            part = low[low.step.between(left, right)]
            if len(part):
                summaries.append({'policy': policy, 'scope': f'serve_low_safe_steps{left}_{right}', **distribution_stats(part.safe_quasi_count)})
    pd.DataFrame(summaries).to_csv(args.output_dir / 'quasi_count_summary.csv', index=False)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    timing = pd.DataFrame(build_rows + benchmark_actor(agent, snapshots, args.repetitions))
    timing.to_csv(args.output_dir / 'snapshot_timing_samples.csv', index=False)
    timing_summary = timing.groupby(['stage', 'mode'], sort=False).agg(
        snapshot_count=('median_ms', 'size'), mean_snapshot_median_ms=('median_ms', 'mean'),
        median_snapshot_median_ms=('median_ms', 'median'), p95_snapshot_median_ms=('median_ms', lambda x: x.quantile(.95)),
        mean_batch_size=('batch_size', 'mean'), mean_candidate_slots=('candidate_slots', 'mean'),
        max_candidate_slots=('candidate_slots', 'max'),
    ).reset_index()
    timing_summary.to_csv(args.output_dir / 'timing_summary.csv', index=False)
    cpu_info = Path('/proc/cpuinfo')
    cpu_model = platform.processor()
    if cpu_info.is_file():
        cpu_model = next((line.split(':', 1)[1].strip()
                          for line in cpu_info.read_text().splitlines()
                          if line.startswith('model name')), cpu_model)
    (args.output_dir / 'analysis_config.json').write_text(json.dumps({
        'seeds': args.seeds, 'max_steps': args.max_steps, 'communication_range_km': COMM_RANGE,
        'rollout_top_k': TOP_K_MCS_CANDIDATES, 'v15_checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_metadata': metadata, 'cpu': platform.processor(),
        'cpu_model': cpu_model, 'device': 'cpu',
        'cuda_available': torch.cuda.is_available(), 'torch_threads': torch.get_num_threads(),
        'torch_version': torch.__version__, 'snapshot_count': len(snapshots),
        'timing_repetitions': args.repetitions, 'warmup_calls_per_case': 5,
        'benchmark_modes': ['topk5', 'topk10', 'all_batch_padding', 'all_fixed301'],
        'saved_runtime_configuration_changed': False,
        'training_backward_benchmarked': False,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(timing_summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
