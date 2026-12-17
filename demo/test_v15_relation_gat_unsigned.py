"""Evaluate Relation-GAT-Unsigned episode 300 on fixed seeds 1050--1099."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from global_unsigned_graph_v15 import RelationUnsignedMAPPOAgent
from test import build_summary, resolve_device
import test_v12 as v12_test
from train_v15 import V15MultiAgentEnv


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = (
    PROJECT_DIR
    / 'training_results_v15_ablation'
    / 'Relation-GAT-Unsigned'
    / 'model_episode_300.pt'
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_DIR
    / 'test_results_v15_ablation'
    / 'Relation-GAT-Unsigned'
)
DEFAULT_SEEDS = tuple(range(1050, 1100))
POLICY_NAME = 'relation_gat_unsigned_episode300'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate Relation-GAT-Unsigned on fixed scenarios'
    )
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        '--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS)
    )
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument(
        '--device', choices=('auto', 'cpu', 'cuda'), default='cpu'
    )
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--no-save', action='store_true')
    return parser.parse_args()


def evaluate(agent, checkpoint, metadata, seed, max_steps):
    original_environment = v12_test.V12MultiAgentEnv
    v12_test.V12MultiAgentEnv = V15MultiAgentEnv
    try:
        row = v12_test.evaluate_scenario(
            policy_name=POLICY_NAME,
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
    row['policy_type'] = 'v15_relation_gat_unsigned_single_channel'
    row['low_mode'] = 'relation_gat_unsigned_deterministic_greedy'
    agent.low_actor.pop_diagnostics()
    return row


def main():
    args = parse_args()
    seeds = [int(seed) for seed in args.seeds]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('seeds must be non-empty and unique')
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'checkpoint not found: {checkpoint}')

    device = resolve_device(args.device)
    torch.set_num_threads(int(args.torch_threads))
    agent, metadata = RelationUnsignedMAPPOAgent.from_checkpoint(
        checkpoint, device=device
    )
    agent.eval()
    agent.deterministic_low_actions = True

    print(
        f'device={device} checkpoint={checkpoint.name} '
        f'paired_scenarios={len(seeds)} max_steps={args.max_steps}'
    )
    rows = []
    for seed in seeds:
        row = evaluate(agent, checkpoint, metadata, seed, args.max_steps)
        rows.append(row)
        print(
            f'{POLICY_NAME} seed={seed} '
            f'success={row["ev_charge_success_ratio"]:.4f} '
            f'mcs_success={row["successful_ev_mcs_count"]} '
            f'mcs_profit={row["avg_mcs_profit"]:.2f}'
        )

    scenarios = pd.DataFrame(rows).sort_values('scenario_seed').reset_index(
        drop=True
    )
    summary = build_summary(scenarios)
    if args.no_save:
        print(summary.to_string(index=False))
        return

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios.to_csv(output_dir / 'relation_gat_unsigned_scenarios.csv', index=False)
    summary.to_csv(output_dir / 'relation_gat_unsigned_summary.csv', index=False)
    config = {
        'evaluated_at': datetime.now().astimezone().isoformat(
            timespec='seconds'
        ),
        'policy_name': POLICY_NAME,
        'checkpoint': str(checkpoint),
        'checkpoint_metadata': metadata,
        'seeds': seeds,
        'scenario_count': len(seeds),
        'max_steps': int(args.max_steps),
        'device': device,
        'deterministic_low_actions': True,
    }
    (output_dir / 'relation_gat_unsigned_config.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(f'\nSaved: {output_dir}')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
