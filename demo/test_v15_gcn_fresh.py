"""Paired evaluation of the new GCN against saved XORSGCN fixed scenarios."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from agent_v15_gcn_fresh import FreshGCNAgent
from test import build_summary, resolve_device
import test_v12 as common_test
from train_v15_outcome_reward import V15OutcomeRewardEnv


PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE = PROJECT / 'test_results_v15_xorsgcn_best_ep2208_seeds3000_3099'


def evaluate(agent, checkpoint, metadata, seed, max_steps):
    """Exactly the same environment and decision lifecycle as XOR evaluation."""
    if agent.node_features == 'optimized':
        from evaluate_node_features_v15 import evaluate_optimized
        return evaluate_optimized(agent, checkpoint, metadata, seed, max_steps, 'v15-gcn-fresh')
    original = common_test.V12MultiAgentEnv
    common_test.V12MultiAgentEnv = V15OutcomeRewardEnv
    agent.eval()
    agent.deterministic_low_actions = True
    try:
        row = common_test.evaluate_scenario(policy_name='v15-gcn-fresh', policy_type='v12',
            scenario_seed=int(seed), max_steps=int(max_steps), checkpoint_path=checkpoint,
            checkpoint_metadata=metadata, agent=agent)
    finally:
        common_test.V12MultiAgentEnv = original
        V15OutcomeRewardEnv.instances.pop(int(seed), None)
    row['policy_type'] = agent.ARCHITECTURE
    row['low_mode'] = 'fresh_gcn_metric_decoder_deterministic_greedy'
    return row


def seed_audit(checkpoint, seeds):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    configured_log = saved.get('metadata', {}).get('config', {}).get('training_log_path')
    log = Path(configured_log) if configured_log else checkpoint.parent / 'training_log.csv'
    with log.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    used = {int(row['scenario_seed']) for row in rows}
    overlap = sorted(used.intersection(seeds))
    if overlap:
        raise ValueError(f'Test seeds occurred in training: {overlap}')
    return {'training_log': str(log), 'training_episode_count': len(rows),
        'last_training_episode': int(rows[-1]['episode']),
        'training_seed_min': min(used), 'training_seed_max': max(used),
        'training_unique_seed_count': len(used), 'train_test_intersection': overlap,
        'training_log_sha256': hashlib.sha256(log.read_bytes()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=PROJECT / 'training_results_v15_gcn' / 'best_model.pt')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(3000, 3050)))
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='cuda')
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--reference-dir', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--output-dir', type=Path,
        default=PROJECT / 'test_results_v15_gcn_best_ep2208_seeds3000_3049')
    args = parser.parse_args(argv)
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Evaluation seeds must be nonempty and unique')
    if min(args.max_steps, args.torch_threads) <= 0:
        raise ValueError('Step/thread counts must be positive')
    checkpoint = args.checkpoint.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if (output / 'gcn_scenarios.csv').exists():
        raise ValueError('Evaluation results already exist; choose a new output directory')
    reference_dir = args.reference_dir.expanduser().resolve()
    reference_config = json.loads((reference_dir / 'xorsgcn_config.json').read_text())
    device = resolve_device(args.device)
    if (reference_config['max_steps'] != args.max_steps or reference_config['device'] != device
            or not reference_config['deterministic_low_actions']):
        raise ValueError('Evaluation settings do not match the XOR reference')
    reference = pd.read_csv(reference_dir / 'xorsgcn_scenarios.csv')
    reference = reference[reference.scenario_seed.isin(args.seeds)].sort_values('scenario_seed')
    if len(reference) != len(args.seeds) or reference.scenario_seed.nunique() != len(args.seeds):
        raise ValueError('Reference does not contain exactly one result for each requested seed')
    audit = {'gcn': seed_audit(checkpoint, args.seeds),
        'xorsgcn': seed_audit(Path(reference_config['checkpoint']), args.seeds)}
    torch.set_num_threads(args.torch_threads)
    agent, metadata = FreshGCNAgent.from_checkpoint(checkpoint, device=device)
    reference_schema = reference_config.get('feature_schema', reference_config.get(
        'checkpoint_metadata', {}).get('config', {}).get('graph_feature_schema'))
    if reference_schema != agent.feature_schema:
        raise ValueError('GCN/XOR reference raw node feature schemas differ; evaluate matching feature versions')
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    config = {
        'evaluated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_hash,
        'checkpoint_metadata': metadata, 'architecture': agent.ARCHITECTURE,
        'aggregation_config': agent.aggregation_config, 'seeds': args.seeds,
        'feature_schema': agent.feature_schema,
        'max_steps': args.max_steps, 'device': device, 'torch_threads': args.torch_threads,
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'deterministic_low_actions': True, 'reference_dir': str(reference_dir),
        'comparison_scope': 'requested_50_seed_subset_not_XOR_full_100',
        'metric_contract': 'same_legacy_fixed_scenario_metrics_as_XOR; delay_is_all_EV_total_wait_time_min',
        'seed_audit': audit,
    }
    config_path = output / 'gcn_config.json'
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    reference.to_csv(output / 'xorsgcn_matched_scenarios.csv', index=False)
    rows = []
    with (output / 'gcn_scenarios.csv').open('x', newline='', encoding='utf-8') as handle:
        writer = None
        for seed in args.seeds:
            row = evaluate(agent, checkpoint, metadata, seed, args.max_steps)
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(f'v15-gcn-fresh seed={seed} success={row["ev_charge_success_ratio"]:.4f} '
                  f'mcs_success={row["successful_ev_mcs_count"]} mcs_profit={row["avg_mcs_profit"]:.2f}', flush=True)
    scenarios = pd.DataFrame(rows).sort_values('scenario_seed')
    if set(scenarios.scenario_seed) != set(reference.scenario_seed):
        raise RuntimeError('Paired scenario sets do not match')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_hash:
        raise RuntimeError('Checkpoint changed while evaluation was running')
    build_summary(scenarios).to_csv(output / 'gcn_summary.csv', index=False)
    combined = pd.concat((reference, scenarios), ignore_index=True)
    summary = build_summary(combined)
    summary.to_csv(output / 'paired_summary.csv', index=False)
    metrics = ['ev_charge_success_ratio', 'ev_success_count', 'ev_failure_count',
        'successful_ev_mcs_count', 'successful_ev_fcs_count', 'avg_mcs_profit',
        'avg_ev_charging_delay_min']
    paired = scenarios[['scenario_seed', *metrics]].merge(reference[['scenario_seed', *metrics]],
        on='scenario_seed', suffixes=('_gcn', '_xorsgcn'), validate='one_to_one')
    for metric in metrics:
        paired[metric + '_gcn_minus_xorsgcn'] = paired[metric + '_gcn'] - paired[metric + '_xorsgcn']
    paired.to_csv(output / 'paired_scenarios.csv', index=False)
    config.update(completed_scenario_count=len(scenarios), checkpoint_unchanged=True)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    print(summary[['policy_name', 'checkpoint_episode', 'scenario_count',
        'ev_charge_success_ratio', 'avg_mcs_profit']].to_string(index=False))
    print(f'Saved: {output}', flush=True)


if __name__ == '__main__':
    main()
