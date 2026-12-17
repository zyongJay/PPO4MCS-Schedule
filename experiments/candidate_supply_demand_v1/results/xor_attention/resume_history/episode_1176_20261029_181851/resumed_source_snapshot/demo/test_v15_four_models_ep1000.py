"""Paired fixed-scenario evaluation of the four v15-family episode-1000 models."""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from global_unsigned_graph_v15 import (
    HomogeneousUnsignedMAPPOAgent,
    RelationUnsignedMAPPOAgent,
)
from test import build_summary, resolve_device
import test_v12 as v12_test
from train_v15 import V15MultiAgentEnv
from v15_nodeonly import V15NodeOnlyMAPPOAgent
from v15_signed_graph import V15SignedGraphMAPPOAgent


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SEEDS = tuple(range(1050, 1100))
DEFAULT_OUTPUT_DIR = (
    PROJECT_DIR / 'test_results_v15_ablation' / 'episode1000_four_models'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Paired fixed-scenario test for four v15 episode-1000 models'
    )
    parser.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS))
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='cpu')
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def policy_specs():
    return (
        (
            'v15_nodeonly_episode1000',
            'v15_nodeonly_no_signed_message_passing',
            'v15_nodeonly_deterministic_greedy',
            PROJECT_DIR / 'training_results_v15_nodeonly' / 'model_episode_1000.pt',
            V15NodeOnlyMAPPOAgent,
        ),
        (
            'gat_unsigned_episode1000',
            'v15_gat_unsigned_shared_qkv_single_channel',
            'gat_unsigned_deterministic_greedy',
            PROJECT_DIR / 'training_results_v15_ablation' / 'GAT-Unsigned' / 'model_episode_1000.pt',
            HomogeneousUnsignedMAPPOAgent,
        ),
        (
            'relation_gat_unsigned_episode1000',
            'v15_relation_gat_unsigned_single_channel',
            'relation_gat_unsigned_deterministic_greedy',
            PROJECT_DIR / 'training_results_v15_ablation' / 'Relation-GAT-Unsigned' / 'model_episode_1000.pt',
            RelationUnsignedMAPPOAgent,
        ),
        (
            'v15_signed_episode1000',
            'v15_global_binary_signed_attention_graph',
            'v15_signed_graph_deterministic_greedy',
            PROJECT_DIR / 'training_results_v15' / 'model_episode_1000.pt',
            V15SignedGraphMAPPOAgent,
        ),
    )


def evaluate_one(agent, policy_name, policy_type, low_mode, checkpoint, metadata, seed, max_steps):
    original_environment = v12_test.V12MultiAgentEnv
    v12_test.V12MultiAgentEnv = V15MultiAgentEnv
    try:
        row = v12_test.evaluate_scenario(
            policy_name=policy_name,
            # The shared evaluator dispatches only its legacy internal label;
            # replace it with the precise v15-family label below.
            policy_type='v12',
            scenario_seed=int(seed),
            max_steps=int(max_steps),
            checkpoint_path=checkpoint,
            checkpoint_metadata=metadata,
            agent=agent,
        )
    finally:
        v12_test.V12MultiAgentEnv = original_environment
        V15MultiAgentEnv.instances.pop(int(seed), None)
    row['policy_type'] = policy_type
    row['low_mode'] = low_mode
    agent.low_actor.pop_diagnostics()
    return row


def paired_comparison(scenarios: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        'ev_charge_success_ratio', 'ev_population_success_ratio',
        'ev_success_count', 'ev_failure_count', 'avg_mcs_profit',
        'avg_fcs_profit', 'successful_ev_mcs_count',
        'successful_ev_fcs_count', 'target_conflict_rate',
        'spatial_conflict_rate', 'avg_ev_extra_distance_km',
        'avg_ev_charging_delay_min',
    )
    policies = list(dict.fromkeys(scenarios['policy_name']))
    rows = []
    for left_index, left in enumerate(policies):
        left_rows = scenarios[scenarios.policy_name == left].set_index('scenario_seed')
        for right in policies[left_index + 1:]:
            right_rows = scenarios[scenarios.policy_name == right].set_index('scenario_seed')
            common = left_rows.index.intersection(right_rows.index).sort_values()
            for metric in metrics:
                if metric not in left_rows or metric not in right_rows:
                    continue
                delta = (
                    right_rows.loc[common, metric].astype(float).to_numpy()
                    - left_rows.loc[common, metric].astype(float).to_numpy()
                )
                stderr = float(np.std(delta, ddof=1) / math.sqrt(len(delta)))
                margin = 2.009575 * stderr if len(delta) > 1 else 0.0
                rows.append({
                    'left_policy': left,
                    'right_policy': right,
                    'metric': metric,
                    'scenario_count': int(len(delta)),
                    'left_mean': float(left_rows.loc[common, metric].astype(float).mean()),
                    'right_mean': float(right_rows.loc[common, metric].astype(float).mean()),
                    'right_minus_left_mean': float(np.mean(delta)),
                    'right_minus_left_ci95_low': float(np.mean(delta) - margin),
                    'right_minus_left_ci95_high': float(np.mean(delta) + margin),
                })
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    seeds = [int(seed) for seed in args.seeds]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('seeds must be non-empty and unique')
    if args.max_steps <= 0:
        raise ValueError('max-steps must be positive')

    device = resolve_device(args.device)
    torch.set_num_threads(int(args.torch_threads))
    loaded = []
    for name, policy_type, low_mode, checkpoint, agent_cls in policy_specs():
        checkpoint = checkpoint.resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f'missing checkpoint: {checkpoint}')
        agent, metadata = agent_cls.from_checkpoint(checkpoint, device=device)
        if int(metadata.get('episode', -1)) != 1000:
            raise ValueError(f'{checkpoint} is not an episode-1000 checkpoint')
        agent.eval()
        agent.deterministic_low_actions = True
        loaded.append((name, policy_type, low_mode, checkpoint, agent, metadata))

    print(
        f'device={device} policies={len(loaded)} paired_scenarios={len(seeds)} '
        f'max_steps={args.max_steps}'
    )
    rows = []
    for name, policy_type, low_mode, checkpoint, agent, metadata in loaded:
        for seed in seeds:
            row = evaluate_one(
                agent, name, policy_type, low_mode, checkpoint, metadata,
                seed, args.max_steps,
            )
            rows.append(row)
            print(
                f'{name} seed={seed} '
                f'success={row["ev_charge_success_ratio"]:.4f} '
                f'mcs_profit={row["avg_mcs_profit"]:.2f}'
            )

    scenarios = pd.DataFrame(rows).sort_values(
        ['policy_name', 'scenario_seed']
    ).reset_index(drop=True)
    summary = build_summary(scenarios)
    paired = paired_comparison(scenarios)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios.to_csv(output_dir / 'four_models_ep1000_scenarios.csv', index=False)
    summary.to_csv(output_dir / 'four_models_ep1000_summary.csv', index=False)
    paired.to_csv(output_dir / 'four_models_ep1000_paired_comparison.csv', index=False)
    config = {
        'evaluated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'seeds': seeds,
        'scenario_count_per_policy': len(seeds),
        'max_steps': int(args.max_steps),
        'device': device,
        'torch_threads': int(args.torch_threads),
        'deterministic_low_actions': True,
        'policies': [
            {
                'name': name,
                'policy_type': policy_type,
                'low_mode': low_mode,
                'checkpoint': str(checkpoint),
                'metadata': metadata,
            }
            for name, policy_type, low_mode, checkpoint, _agent, metadata in loaded
        ],
    }
    (output_dir / 'four_models_ep1000_config.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print('\nSaved:', output_dir)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
