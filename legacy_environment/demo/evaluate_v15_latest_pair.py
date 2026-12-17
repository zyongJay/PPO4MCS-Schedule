"""Read-only latest-32dim paired evaluation, with incremental scenario output."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
import multiprocessing
from pathlib import Path


PROJECT = Path(__file__).resolve().parent.parent
SEEDS = list(range(3000, 3100))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate_model(name, output):
    import pandas as pd
    import torch
    from agent_v15_gcn_fresh import FreshGCNAgent
    from agent_v15_xorsgcn import V15XorSGCNAgent
    from evaluate_node_features_v15 import OptimizedEvaluationEnv, evaluate_optimized
    from metrics_v15_xorsgcn import episode_business_metrics
    from test import build_summary
    from test_v15_gcn_fresh import seed_audit

    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU evaluation requested but CUDA unavailable')
    checkpoint = PROJECT / f'training_results_v15_{name}/32dim/latest_model.pt'
    before = digest(checkpoint)
    cls = FreshGCNAgent if name == 'gcn' else V15XorSGCNAgent
    agent, metadata = cls.from_checkpoint(checkpoint, device='cuda')
    if (metadata['episode'] != 2500 or agent.node_features != 'optimized'
            or agent.graph_input_dim != 32 or agent.graph_output_dim != 64 or agent.task_dim != 32):
        raise ValueError('Expected optimized 32dim latest checkpoint at episode 2500')
    audit = seed_audit(checkpoint, SEEDS)
    directory = Path(output) / name
    directory.mkdir(exist_ok=False)
    config = {
        'started_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'checkpoint': str(checkpoint), 'checkpoint_sha256': before,
        'checkpoint_metadata': metadata, 'feature_schema': agent.feature_schema,
        'seeds': SEEDS, 'max_steps': 200, 'device': 'cuda', 'torch_threads': 1,
        'deterministic_low_actions': True, 'seed_audit': audit,
        'metric_contract': 'legacy fixed-scenario metrics preserved; task_* use current training business contract',
        'task_delay': 'IEV wait_time_steps * STEP_DURATION_MIN averaged over success+failure',
        'task_order_profit': 'MCS order margin + FCS EV-only margin; exclude FCS->MCS recharge',
        'task_profit': 'task_total_ev_charging_net_profit additionally deducts realized MCS reposition/recharge travel cost',
        'completed_scenario_count': 0,
    }
    config_path = directory / 'config.json'
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    original_metrics = OptimizedEvaluationEnv.metrics

    def augmented_metrics(env):
        # Read-only terminal accounting. Do not overwrite legacy metric names.
        metrics = original_metrics(env)
        metrics.update({'task_' + key: value for key, value in episode_business_metrics(env.world).items()})
        return metrics

    OptimizedEvaluationEnv.metrics = augmented_metrics
    rows = []
    try:
        with (directory / 'scenarios.csv').open('x', newline='', encoding='utf-8') as handle:
            writer = None
            for index, seed in enumerate(SEEDS, 1):
                row = evaluate_optimized(agent, checkpoint, metadata, seed, 200,
                                         'v15-gcn-fresh' if name == 'gcn' else 'v15-xorsgcn')
                if (row['steps'] != 200 or row['checkpoint_episode'] != 2500
                        or row['ev_success_count'] != row['task_success_count']
                        or row['ev_failure_count'] != row['task_failure_count']
                        or abs(row['ev_charge_success_ratio'] - row['task_charge_success_rate']) > 1e-12):
                    raise RuntimeError('Scenario identity or metric accounting mismatch')
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                print(f'{name} {index}/100 seed={seed} success={row["ev_charge_success_ratio"]:.6f} '
                      f'wait={row["task_avg_ev_charging_delay_min"]:.4f} '
                      f'net_profit={row["task_total_ev_charging_net_profit"]:.2f}', flush=True)
    finally:
        OptimizedEvaluationEnv.metrics = original_metrics
    if digest(checkpoint) != before or digest(audit['training_log']) != audit['training_log_sha256']:
        raise RuntimeError('Checkpoint or training log changed during evaluation')
    frame = pd.DataFrame(rows)
    build_summary(frame).to_csv(directory / 'summary.csv', index=False)
    config.update(completed_scenario_count=len(rows), checkpoint_unchanged=True,
                  completed_at=datetime.now().astimezone().isoformat(timespec='seconds'))
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    return str(directory)


def main():
    import numpy as np
    import pandas as pd
    from test import build_summary

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as executor:
        futures = [executor.submit(evaluate_model, name, output) for name in ('xorsgcn', 'gcn')]
        for future in futures:
            print('Completed:', future.result(), flush=True)
    frames = {name: pd.read_csv(output / name / 'scenarios.csv').sort_values('scenario_seed')
              for name in ('xorsgcn', 'gcn')}
    for frame in frames.values():
        if len(frame) != 100 or frame.scenario_seed.tolist() != SEEDS:
            raise RuntimeError('Expected 100 paired unique scenarios')
    summary = build_summary(pd.concat(list(frames.values()), ignore_index=True))
    summary.to_csv(output / 'paired_summary.csv', index=False)
    metrics = ['ev_charge_success_ratio', 'ev_success_count', 'ev_failure_count',
               'successful_ev_mcs_count', 'successful_ev_fcs_count', 'avg_mcs_profit',
               'task_avg_ev_charging_delay_min', 'task_total_ev_charging_profit',
               'task_total_ev_charging_net_profit']
    paired = frames['xorsgcn'][['scenario_seed', *metrics]].merge(
        frames['gcn'][['scenario_seed', *metrics]], on='scenario_seed',
        suffixes=('_xorsgcn', '_gcn'), validate='one_to_one')
    for metric in metrics:
        paired[metric + '_xorsgcn_minus_gcn'] = paired[metric + '_xorsgcn'] - paired[metric + '_gcn']
    paired.to_csv(output / 'paired_scenarios.csv', index=False)
    differences = paired.ev_charge_success_ratio_xorsgcn_minus_gcn.to_numpy()
    rng = np.random.default_rng(20261016)
    bootstrap = differences[rng.integers(0, 100, size=(20000, 100))].mean(axis=1)
    statistics = {
        'scenario_count_per_model': 100, 'seeds': SEEDS,
        'xorsgcn_wins': int((differences > 1e-12).sum()),
        'gcn_wins': int((differences < -1e-12).sum()), 'ties': int((abs(differences) <= 1e-12).sum()),
        'success_difference_percentage_points_xorsgcn_minus_gcn': float(differences.mean() * 100),
        'paired_scenario_bootstrap_95pct_interval_pp': (np.quantile(bootstrap, [.025, .975]) * 100).tolist(),
        'uncertainty_scope': 'fixed scenario variability only, not independent training seed variability',
    }
    (output / 'paired_statistics.json').write_text(json.dumps(statistics, ensure_ascii=False, indent=2))
    print(summary[['policy_name', 'checkpoint_episode', 'scenario_count', 'ev_charge_success_ratio',
                   'task_avg_ev_charging_delay_min', 'task_total_ev_charging_net_profit']].to_string(index=False), flush=True)
    print(json.dumps(statistics, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
