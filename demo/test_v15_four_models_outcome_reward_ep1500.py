"""Paired fixed-scenario evaluation of outcome-reward v15-family models.

Every policy is evaluated on seeds 1050--1099 with the same physical v15
environment, fixed strict 40 kWh High decision rule embedded in its checkpoint
metadata, and deterministic greedy Low choices.  The only variable is the
trained Low graph encoder.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from global_gcn_v15 import HomogeneousGCNMAPPOAgent
from global_unsigned_graph_v15 import (
    HomogeneousUnsignedMAPPOAgent,
    RelationUnsignedMAPPOAgent,
)
from test import build_summary, resolve_device
import test_v12 as v12_test
from train_v15 import V15MultiAgentEnv
from v15_signed_graph import V15SignedGraphMAPPOAgent


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SEEDS = tuple(range(1050, 1100))
DEFAULT_OUTPUT_DIR = (
    PROJECT_DIR / 'test_results_v15_ablation_outcome_reward_1500'
    / 'four_models_ep1500'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Paired fixed-scenario evaluation for four outcome-reward '
            'v15-family episode-1500 models'
        )
    )
    parser.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS))
    parser.add_argument(
        '--checkpoint-episode', type=int, default=1500,
        help='Episode number shared by all four evaluated checkpoints',
    )
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='cuda')
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def policy_specs(checkpoint_episode: int):
    episode = int(checkpoint_episode)
    checkpoint_name = f'model_episode_{episode}.pt'
    root = PROJECT_DIR / 'training_results_v15_ablation_outcome_reward_1500'
    return (
        (
            f'gcn_outcome_reward_episode{episode}',
            'v15_homogeneous_gcn_unsigned',
            'gcn_deterministic_greedy',
            root / 'GCN' / checkpoint_name,
            HomogeneousGCNMAPPOAgent,
        ),
        (
            f'gat_unsigned_outcome_reward_episode{episode}',
            'v15_gat_unsigned_shared_qkv_single_channel',
            'gat_unsigned_deterministic_greedy',
            root / 'GAT-Unsigned' / checkpoint_name,
            HomogeneousUnsignedMAPPOAgent,
        ),
        (
            f'relation_gat_unsigned_outcome_reward_episode{episode}',
            'v15_relation_gat_unsigned_single_channel',
            'relation_gat_unsigned_deterministic_greedy',
            root / 'Relation-GAT-Unsigned' / checkpoint_name,
            RelationUnsignedMAPPOAgent,
        ),
        (
            f'v15_signed_outcome_reward_episode{episode}',
            'v15_global_binary_signed_attention_graph',
            'v15_signed_graph_deterministic_greedy',
            PROJECT_DIR / 'training_results_v15_outcome_reward' / checkpoint_name,
            V15SignedGraphMAPPOAgent,
        ),
    )


def evaluate_one(
    agent, policy_name, policy_type, low_mode, checkpoint, metadata, seed,
    max_steps,
):
    original_environment = v12_test.V12MultiAgentEnv
    v12_test.V12MultiAgentEnv = V15MultiAgentEnv
    try:
        row = v12_test.evaluate_scenario(
            policy_name=policy_name,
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
        left_rows = scenarios[scenarios.policy_name == left].set_index(
            'scenario_seed'
        )
        for right in policies[left_index + 1:]:
            right_rows = scenarios[scenarios.policy_name == right].set_index(
                'scenario_seed'
            )
            common = left_rows.index.intersection(right_rows.index).sort_values()
            for metric in metrics:
                if metric not in left_rows or metric not in right_rows:
                    continue
                delta = (
                    right_rows.loc[common, metric].astype(float).to_numpy()
                    - left_rows.loc[common, metric].astype(float).to_numpy()
                )
                stderr = float(delta.std(ddof=1) / math.sqrt(len(delta)))
                margin = 2.009575 * stderr if len(delta) > 1 else 0.0
                rows.append({
                    'left_policy': left,
                    'right_policy': right,
                    'metric': metric,
                    'scenario_count': int(len(delta)),
                    'left_mean': float(
                        left_rows.loc[common, metric].astype(float).mean()
                    ),
                    'right_mean': float(
                        right_rows.loc[common, metric].astype(float).mean()
                    ),
                    'right_minus_left_mean': float(delta.mean()),
                    'right_minus_left_ci95_low': float(delta.mean() - margin),
                    'right_minus_left_ci95_high': float(delta.mean() + margin),
                })
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    seeds = [int(seed) for seed in args.seeds]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('seeds must be non-empty and unique')
    if args.max_steps <= 0:
        raise ValueError('max-steps must be positive')
    if args.checkpoint_episode <= 0:
        raise ValueError('checkpoint-episode must be positive')

    device = resolve_device(args.device)
    torch.set_num_threads(int(args.torch_threads))
    loaded = []
    for name, policy_type, low_mode, checkpoint, agent_cls in policy_specs(
        args.checkpoint_episode
    ):
        checkpoint = checkpoint.resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f'missing checkpoint: {checkpoint}')
        agent, metadata = agent_cls.from_checkpoint(checkpoint, device=device)
        if int(metadata.get('episode', -1)) != args.checkpoint_episode:
            raise ValueError(
                f'{checkpoint} is not an episode-{args.checkpoint_episode} checkpoint'
            )
        agent.eval()
        agent.deterministic_low_actions = True
        # Instrumentation is disabled during training and has no semantic
        # effect.  Keep evaluation equally free of diagnostic overhead.
        agent.set_graph_diagnostics_enabled(False)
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
    stem = f'four_models_outcome_ep{args.checkpoint_episode}'
    scenarios.to_csv(output_dir / f'{stem}_scenarios.csv', index=False)
    summary.to_csv(output_dir / f'{stem}_summary.csv', index=False)
    paired.to_csv(
        output_dir / f'{stem}_paired_comparison.csv',
        index=False,
    )
    config = {
        'evaluated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'seeds': seeds,
        'scenario_count_per_policy': len(seeds),
        'max_steps': int(args.max_steps),
        'checkpoint_episode': int(args.checkpoint_episode),
        'device': device,
        'torch_threads': int(args.torch_threads),
        'deterministic_low_actions': True,
        'graph_training_diagnostics_enabled': False,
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
    (output_dir / f'{stem}_config.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print('\nSaved:', output_dir)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
