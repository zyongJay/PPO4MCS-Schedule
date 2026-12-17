"""Combine a four-v15-model and one-v17-model fixed-scenario evaluation."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from merge_v15_v17_fixed_scenarios import paired_comparison
from test import build_summary


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = (
    PROJECT_DIR / 'test_results_v15_v17_outcome_reward_2000_seeds3000_3099'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Combine five outcome-reward fixed-scenario evaluations'
    )
    parser.add_argument(
        '--v15-scenarios', type=Path,
        default=DEFAULT_ROOT / 'v15_four'
        / 'four_models_outcome_ep2000_scenarios.csv',
    )
    parser.add_argument(
        '--v17-scenarios', type=Path,
        default=DEFAULT_ROOT / 'v17'
        / 'v17_outcome_reward_episode2000_scenarios.csv',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_ROOT / 'combined')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    v15 = pd.read_csv(args.v15_scenarios.expanduser().resolve())
    v17 = pd.read_csv(args.v17_scenarios.expanduser().resolve())
    scenarios = pd.concat([v15, v17], ignore_index=True, sort=False)
    scenarios = scenarios.sort_values(
        ['policy_name', 'scenario_seed']
    ).reset_index(drop=True)
    if scenarios['policy_name'].nunique() != 5:
        raise ValueError('expected five distinct policies')
    expected = set(range(3000, 3100))
    for name, rows in scenarios.groupby('policy_name'):
        seeds = set(rows['scenario_seed'].astype(int))
        if len(rows) != 100 or seeds != expected:
            raise ValueError(f'{name} does not contain seeds 3000--3099 once')

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios.to_csv(output_dir / 'five_models_scenarios.csv', index=False)
    build_summary(scenarios).to_csv(
        output_dir / 'five_models_summary.csv', index=False
    )
    paired_comparison(scenarios).to_csv(
        output_dir / 'five_models_paired_comparison.csv', index=False
    )
    (output_dir / 'five_models_config.json').write_text(
        json.dumps({
            'evaluated_at': datetime.now().astimezone().isoformat(
                timespec='seconds'
            ),
            'scenario_seeds': list(range(3000, 3100)),
            'scenario_count_per_policy': 100,
            'v15_scenarios': str(args.v15_scenarios.expanduser().resolve()),
            'v17_scenarios': str(args.v17_scenarios.expanduser().resolve()),
        }, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    print(output_dir)


if __name__ == '__main__':
    main()
