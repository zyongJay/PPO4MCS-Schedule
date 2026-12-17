"""Merge two paired 50-scenario evaluation blocks into a 100-scenario table."""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from test import build_summary


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_V15_BASE = (
    PROJECT_DIR
    / 'test_results_v15_ablation_outcome_reward_2000'
    / 'four_models_ep2000'
    / 'four_models_outcome_ep2000_scenarios.csv'
)
DEFAULT_V17_BASE = (
    PROJECT_DIR / 'test_results_v17_ep1000' / 'v17_ep1000_scenarios.csv'
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_DIR / 'test_results_v15_v17_fixed_scenarios_100'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Merge 50+50 fixed-scenario evaluations for v15 and v17'
    )
    parser.add_argument('--v15-base', type=Path, default=DEFAULT_V15_BASE)
    parser.add_argument('--v15-extra', type=Path, required=True)
    parser.add_argument('--v17-base', type=Path, default=DEFAULT_V17_BASE)
    parser.add_argument('--v17-extra', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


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
                margin = 1.984217 * stderr if len(delta) > 1 else 0.0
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


def _read(path: Path, label: str) -> pd.DataFrame:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'missing {label}: {path}')
    table = pd.read_csv(path)
    required = {'policy_name', 'scenario_seed'}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f'{path} missing required columns: {sorted(missing)}')
    return table


def _validate_policy_seeds(scenarios: pd.DataFrame) -> None:
    expected = set(range(1050, 1150))
    for policy_name, rows in scenarios.groupby('policy_name'):
        seeds = set(rows['scenario_seed'].astype(int))
        if len(rows) != 100 or seeds != expected:
            raise ValueError(
                f'{policy_name} must contain exactly seeds 1050--1149 once; '
                f'rows={len(rows)}, min={min(seeds, default=-1)}, '
                f'max={max(seeds, default=-1)}, unique={len(seeds)}'
            )


def main() -> None:
    args = parse_args()
    v15_base = _read(args.v15_base, 'v15 base scenarios')
    v15_extra = _read(args.v15_extra, 'v15 extra scenarios')
    v17_base = _read(args.v17_base, 'v17 base scenarios')
    v17_extra = _read(args.v17_extra, 'v17 extra scenarios')

    scenarios = pd.concat(
        [v15_base, v15_extra, v17_base, v17_extra],
        ignore_index=True,
        sort=False,
    ).sort_values(['policy_name', 'scenario_seed']).reset_index(drop=True)
    duplicated = scenarios.duplicated(['policy_name', 'scenario_seed'])
    if bool(duplicated.any()):
        raise ValueError('duplicate policy/scenario rows in merged evaluation')
    _validate_policy_seeds(scenarios)
    if scenarios['policy_name'].nunique() != 5:
        raise ValueError('expected exactly five policies after merging')

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(scenarios)
    paired = paired_comparison(scenarios)
    scenarios.to_csv(output_dir / 'five_models_100_scenarios.csv', index=False)
    summary.to_csv(output_dir / 'five_models_100_summary.csv', index=False)
    paired.to_csv(output_dir / 'five_models_100_paired_comparison.csv', index=False)
    config = {
        'evaluated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'scenario_seeds': list(range(1050, 1150)),
        'scenario_count_per_policy': 100,
        'v15_base_scenarios': str(args.v15_base.expanduser().resolve()),
        'v15_extra_scenarios': str(args.v15_extra.expanduser().resolve()),
        'v17_base_scenarios': str(args.v17_base.expanduser().resolve()),
        'v17_extra_scenarios': str(args.v17_extra.expanduser().resolve()),
        'notes': (
            'The four v15-family policies use outcome-reward episode-2000 '
            'checkpoints. v17 uses its latest episode-1000 checkpoint and '
            'was trained under its own v17 reward/training configuration.'
        ),
    }
    (output_dir / 'five_models_100_config.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print('Saved:', output_dir)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
