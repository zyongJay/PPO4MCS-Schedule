"""Evaluate full v15-xorsgcn checkpoints with the common fixed-scenario runner."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

import pandas as pd
import torch

from agent_v15_xorsgcn import V15XorSGCNAgent
from global_xor_sgcn_v15 import AGGREGATION_CONFIG
from test import build_summary, resolve_device
import test_v12 as v12_test
from train_v15_outcome_reward import V15OutcomeRewardEnv


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = PROJECT_DIR / 'training_results_v15_xorsgcn' / 'latest_model.pt'
DEFAULT_OUTPUT_DIR = PROJECT_DIR / 'test_results_v15_xorsgcn'


def evaluate(agent, checkpoint, metadata, seed, max_steps):
    """Use identical simulation, legal actions, matching and business metrics."""
    if agent.node_features == 'optimized':
        from evaluate_node_features_v15 import evaluate_optimized
        return evaluate_optimized(agent, checkpoint, metadata, seed, max_steps, 'v15-xorsgcn')
    original_environment = v12_test.V12MultiAgentEnv
    v12_test.V12MultiAgentEnv = V15OutcomeRewardEnv
    agent.eval()
    agent.deterministic_low_actions = True
    try:
        row = v12_test.evaluate_scenario(
            policy_name='v15-xorsgcn', policy_type='v12', scenario_seed=int(seed),
            max_steps=int(max_steps), checkpoint_path=checkpoint,
            checkpoint_metadata=metadata, agent=agent)
    finally:
        v12_test.V12MultiAgentEnv = original_environment
        V15OutcomeRewardEnv.instances.pop(int(seed), None)
    row['policy_type'] = V15XorSGCNAgent.ARCHITECTURE
    row['low_mode'] = 'xor_sgcn_metric_decoder_deterministic_greedy'
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(1050, 1100)))
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='cpu')
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--no-save', action='store_true')
    args = parser.parse_args(argv)
    if not args.seeds or len(args.seeds) != len(set(args.seeds)):
        raise ValueError('fixed scenario seeds must be nonempty and unique')
    if min(args.max_steps, args.torch_threads) <= 0:
        raise ValueError('max steps and torch threads must be positive')
    checkpoint = args.checkpoint.expanduser().resolve()
    device = resolve_device(args.device)
    torch.set_num_threads(args.torch_threads)
    agent, metadata = V15XorSGCNAgent.from_checkpoint(checkpoint, device=device)
    rows = []
    for seed in args.seeds:
        row = evaluate(agent, checkpoint, metadata, seed, args.max_steps)
        rows.append(row)
        print(f'v15-xorsgcn seed={seed} success={row["ev_charge_success_ratio"]:.4f} '
              f'mcs_success={row["successful_ev_mcs_count"]} '
              f'mcs_profit={row["avg_mcs_profit"]:.2f}')
    scenarios = pd.DataFrame(rows).sort_values('scenario_seed').reset_index(drop=True)
    summary = build_summary(scenarios)
    if not args.no_save:
        output = args.output_dir.expanduser().resolve()
        if agent.node_features == 'optimized' and output == DEFAULT_OUTPUT_DIR:
            output = output.with_name(output.name + '_features_v2')
        output.mkdir(parents=True, exist_ok=True)
        scenarios.to_csv(output / 'xorsgcn_scenarios.csv', index=False)
        summary.to_csv(output / 'xorsgcn_summary.csv', index=False)
        (output / 'xorsgcn_config.json').write_text(json.dumps({
            'evaluated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
            'architecture': agent.ARCHITECTURE, 'aggregation_config': AGGREGATION_CONFIG,
            'feature_schema': agent.feature_schema,
            'checkpoint': str(checkpoint), 'checkpoint_metadata': metadata,
            'seeds': args.seeds, 'max_steps': args.max_steps, 'device': device,
            'deterministic_low_actions': True,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Saved: {output}')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
