"""Evaluate v17_hypergraph with the established paired fixed-scene protocol."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from agent_v17_hypergraph import V17HypergraphMAPPOAgent
from test import build_summary, resolve_device
import test_v12 as harness
from train_v17_hypergraph import V17HypergraphEnv


PROJECT_DIR = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description='Fixed-scenario evaluation of v17_hypergraph')
    parser.add_argument('--checkpoint', type=Path, default=(
        PROJECT_DIR / 'training_results_v17_hypergraph' / 'model_episode_2000.pt'
    ))
    parser.add_argument('--policy-name', default='v17_hypergraph_ep2000')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(1050, 1100)))
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_DIR / 'test_results_v17_hypergraph')
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError('scenario seeds must be unique')
    if args.max_steps <= 0 or args.torch_threads <= 0:
        raise ValueError('max-steps and torch-threads must be positive')
    torch.set_num_threads(args.torch_threads)
    device = resolve_device(args.device)
    checkpoint = args.checkpoint.resolve()
    agent, metadata = V17HypergraphMAPPOAgent.from_checkpoint(checkpoint, device=device)
    agent.eval()
    agent.deterministic_low_actions = True
    original = harness.V12MultiAgentEnv
    rows = []
    try:
        harness.V12MultiAgentEnv = V17HypergraphEnv
        for seed in args.seeds:
            try:
                row = harness.evaluate_scenario(
                    policy_name=args.policy_name, policy_type='v12',
                    scenario_seed=seed, max_steps=args.max_steps,
                    checkpoint_path=checkpoint, checkpoint_metadata=metadata, agent=agent,
                )
            finally:
                V17HypergraphEnv.instances.pop(int(seed), None)
            row['policy_type'] = 'v17_hypergraph'
            row['low_mode'] = 'local_ev_fcs_candidate_conditioned_hypergraph_greedy'
            rows.append(row)
            print(f'{args.policy_name} seed={seed} success={row["ev_charge_success_ratio"]:.4f}')
    finally:
        harness.V12MultiAgentEnv = original
    scenarios = pd.DataFrame(rows).sort_values('scenario_seed')
    summary = build_summary(scenarios)
    if not args.no_save:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        scenarios.to_csv(args.output_dir / f'{args.policy_name}_scenarios.csv', index=False)
        summary.to_csv(args.output_dir / f'{args.policy_name}_summary.csv', index=False)
        (args.output_dir / f'{args.policy_name}_config.json').write_text(json.dumps({
            'checkpoint': str(checkpoint),
            'checkpoint_episode': metadata.get('episode'),
            'scenario_seeds': args.seeds, 'max_steps': args.max_steps, 'device': device,
            'fixed_high_threshold_kwh': 40.0, 'deterministic_low_actions': True,
            'model_version': 'v17_hypergraph', 'reward_design': 'v14_outcome_only',
        }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
