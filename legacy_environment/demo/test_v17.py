"""Evaluate the v17 episode-1000 checkpoint on fixed seeds 1050--1099.

The protocol is intentionally identical to the v15/v16 fixed-scenario tests:
deterministic greedy Low actions, strict fixed 40 kWh High rule, 200 simulator
steps and no environment or action-postprocessing changes.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from agent_v17 import V17CandidateConditionedMAPPOAgent
from test import build_summary, resolve_device
import test_v12 as v12_test
from train_v17 import V17MultiAgentEnv


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = (
    PROJECT_DIR / 'training_results_v17' / 'model_episode_1000.pt'
)
DEFAULT_OUTPUT_DIR = PROJECT_DIR / 'test_results_v17_ep1000'
DEFAULT_SEEDS = tuple(range(1050, 1100))
POLICY_NAME = 'v17_ep1000'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate v17 on paired fixed scenarios'
    )
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--policy-name', default=POLICY_NAME)
    parser.add_argument(
        '--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS)
    )
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument(
        '--device', choices=('auto', 'cpu', 'cuda'), default='auto'
    )
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--no-save', action='store_true')
    return parser.parse_args()


def evaluate_v17(policy_name, checkpoint, metadata, agent, seed, max_steps):
    original_environment = v12_test.V12MultiAgentEnv
    v12_test.V12MultiAgentEnv = V17MultiAgentEnv
    try:
        row = v12_test.evaluate_scenario(
            policy_name=policy_name,
            policy_type='v12',
            scenario_seed=seed,
            max_steps=max_steps,
            checkpoint_path=checkpoint,
            checkpoint_metadata=metadata,
            agent=agent,
        )
    finally:
        v12_test.V12MultiAgentEnv = original_environment
        V17MultiAgentEnv.instances.pop(int(seed), None)
    row['policy_type'] = 'v17_candidate_conditioned_hypergraph'
    row['low_mode'] = 'v17_candidate_conditioned_deterministic_greedy'
    agent.low_actor.pop_diagnostics()
    return row


def main():
    args = parse_args()
    seeds = [int(seed) for seed in args.seeds]
    if len(seeds) != len(set(seeds)):
        raise ValueError('scenario seeds must be unique')
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'checkpoint not found: {checkpoint_path}')

    device = resolve_device(args.device)
    torch.set_num_threads(int(args.torch_threads))
    agent, metadata = V17CandidateConditionedMAPPOAgent.from_checkpoint(
        checkpoint_path, device=device
    )
    agent.eval()
    agent.deterministic_low_actions = True

    rows = []
    print(
        f'device={device} checkpoint={checkpoint_path.name} '
        f'policy={args.policy_name} paired_scenarios={len(seeds)} '
        f'max_steps={args.max_steps}'
    )
    for seed in seeds:
        row = evaluate_v17(
            args.policy_name,
            checkpoint_path,
            metadata,
            agent,
            seed,
            int(args.max_steps),
        )
        rows.append(row)
        print(
            f'{args.policy_name} seed={seed} '
            f'success={row["ev_charge_success_ratio"]:.4f} '
            f'mcs_success={row["successful_ev_mcs_count"]} '
            f'mcs_profit={row["avg_mcs_profit"]:.2f}'
        )

    scenarios = pd.DataFrame(rows).sort_values(
        'scenario_seed'
    ).reset_index(drop=True)
    summary = build_summary(scenarios)
    if args.no_save:
        print(summary.to_string(index=False))
        return

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.policy_name
    scenarios.to_csv(output_dir / f'{stem}_scenarios.csv', index=False)
    summary.to_csv(output_dir / f'{stem}_summary.csv', index=False)
    config = {
        'evaluated_at': datetime.now().astimezone().isoformat(
            timespec='seconds'
        ),
        'checkpoint': str(checkpoint_path),
        'checkpoint_episode': int(metadata.get('episode', 1000)),
        'policy_semantics': (
            'v17 candidate-conditioned MCS hypergraph; deterministic greedy '
            'Low; fixed strict remain<40 kWh High option rule'
        ),
        'scenario_seeds': sorted(seeds),
        'scenario_count': len(seeds),
        'max_steps': int(args.max_steps),
        'device': device,
        'simulator_changes': 'none; V17 observation builder only',
        'candidate_conditioning': (
            'aggregate only other MCS nodes that can reach the exact '
            'candidate quasi'
        ),
        'protocol': (
            'Same 50 paired seeds 1050-1099, max_steps=200, fixed strict '
            '40 kWh High rule and deterministic greedy Low policy as v15/v16.'
        ),
    }
    (output_dir / f'{stem}_config.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(f'\nSaved: {output_dir}')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
