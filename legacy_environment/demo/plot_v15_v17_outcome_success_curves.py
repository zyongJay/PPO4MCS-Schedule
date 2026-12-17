"""Plot comparable 2000-episode charging-success learning curves."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / 'analysis_v15_v17_outcome_reward_2000'
MODEL_LOGS = (
    (
        'v15 NodeOnly (to ep. 1000)',
        PROJECT_DIR / 'training_results_v15_nodeonly_outcome_reward'
        / 'training_log.csv',
        '#72B7B2',
        1000,
    ),
    (
        'GCN',
        PROJECT_DIR / 'training_results_v15_ablation_outcome_reward_1500'
        / 'GCN' / 'training_log.csv',
        '#4C78A8',
        2000,
    ),
    (
        'GAT-Unsigned',
        PROJECT_DIR / 'training_results_v15_ablation_outcome_reward_1500'
        / 'GAT-Unsigned' / 'training_log.csv',
        '#F58518',
        2000,
    ),
    (
        'Relation-GAT-Unsigned',
        PROJECT_DIR / 'training_results_v15_ablation_outcome_reward_1500'
        / 'Relation-GAT-Unsigned' / 'training_log.csv',
        '#54A24B',
        2000,
    ),
    (
        'v15 Signed',
        PROJECT_DIR / 'training_results_v15_outcome_reward'
        / 'training_log.csv',
        '#E45756',
        2000,
    ),
    (
        'v17 Outcome',
        PROJECT_DIR / 'training_results_v17_outcome_reward_2000'
        / 'training_log.csv',
        '#B279A2',
        2000,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Plot outcome-reward learning curves through episode 2000'
    )
    parser.add_argument('--window', type=int, default=50)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def _draw(models, output_path: Path, window: int) -> None:
    figure, axis = plt.subplots(figsize=(12, 6.5), constrained_layout=True)
    for name, color, table, smoothed in models:
        axis.plot(
            table['episode'], table['charge_success_rate'], color=color,
            linewidth=0.55, alpha=0.16,
        )
        axis.plot(
            table['episode'], smoothed, color=color, linewidth=2.15,
            label=name,
        )
    axis.axhline(
        0.80, color='#333333', linewidth=1.25, linestyle='--',
        label='80% baseline', zorder=1,
    )
    axis.set_title(
        f'Charging Success Rate During Training (rolling mean = {window})'
    )
    axis.set_xlabel('Episode')
    axis.set_ylabel('EV charging success rate')
    axis.set_xlim(1, 2000)
    axis.set_ylim(0.0, 1.0)
    axis.grid(alpha=0.24)
    axis.legend(loc='lower right', frameon=True)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.window <= 0:
        raise ValueError('--window must be positive')

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    curve_rows = []
    first_reach_rows = []
    models = []
    for name, path, color, final_episode in MODEL_LOGS:
        if not path.is_file():
            raise FileNotFoundError(f'missing training log: {path}')
        table = pd.read_csv(path)
        required = {'episode', 'charge_success_rate'}
        missing = required.difference(table.columns)
        if missing:
            raise ValueError(f'{path} missing columns: {sorted(missing)}')
        table = table.loc[
            table['episode'].between(1, final_episode),
            ['episode', 'charge_success_rate'],
        ].sort_values('episode').drop_duplicates('episode')
        if (
            len(table) != final_episode
            or int(table['episode'].iloc[-1]) != final_episode
        ):
            raise ValueError(
                f'{name} does not contain episodes 1--{final_episode} exactly'
            )
        smoothed = table['charge_success_rate'].rolling(
            window=args.window, min_periods=1
        ).mean()
        # For a convergence threshold, require a complete smoothing window;
        # otherwise a few initial scenarios can cross 80% by chance.
        full_window_smoothed = table['charge_success_rate'].rolling(
            window=args.window, min_periods=args.window
        ).mean()
        reached = table.loc[full_window_smoothed >= 0.80]
        first_reach_rows.append({
            'model': name,
            'rolling_window_episodes': int(args.window),
            'first_episode_rolling_success_at_least_80pct': (
                int(reached['episode'].iloc[0]) if len(reached) else None
            ),
            'rolling_success_rate_at_first_reach': (
                float(full_window_smoothed.loc[reached.index[0]])
                if len(reached) else None
            ),
        })
        models.append((name, color, table, smoothed))
        curve_rows.append(pd.DataFrame({
            'model': name,
            'episode': table['episode'].to_numpy(),
            'charge_success_rate': table['charge_success_rate'].to_numpy(),
            f'rolling_{args.window}_success_rate': smoothed.to_numpy(),
        }))

    _draw(
        models[1:],
        output_dir / 'five_models_outcome_success_rate_ep2000.png',
        args.window,
    )
    _draw(
        models,
        output_dir / 'six_models_outcome_success_rate_ep2000.png',
        args.window,
    )
    pd.concat(curve_rows, ignore_index=True).to_csv(
        output_dir / 'six_models_outcome_success_rate_ep2000.csv', index=False
    )
    pd.DataFrame(first_reach_rows).to_csv(
        output_dir / 'first_reach_80pct_rolling_success.csv', index=False
    )
    print(output_dir / 'five_models_outcome_success_rate_ep2000.png')
    print(output_dir / 'six_models_outcome_success_rate_ep2000.png')


if __name__ == '__main__':
    main()
