"""Merge the two immutable GCN 50-scenario parts; compare 100 paired seeds."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from test import build_summary


PROJECT = Path(__file__).resolve().parent.parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gcn-parts', type=Path, nargs=2, default=[
        PROJECT / 'test_results_v15_gcn_best_ep2208_seeds3000_3049',
        PROJECT / 'test_results_v15_gcn_best_ep2208_seeds3050_3099'])
    parser.add_argument('--reference-dir', type=Path,
        default=PROJECT / 'test_results_v15_xorsgcn_best_ep2208_seeds3000_3099')
    parser.add_argument('--output-dir', type=Path,
        default=PROJECT / 'test_results_v15_gcn_best_ep2208_seeds3000_3099')
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if (output / 'gcn_scenarios.csv').exists():
        raise ValueError('Merged results already exist; do not overwrite')
    parts, configs, sources = [], [], []
    for directory in args.gcn_parts:
        directory = directory.resolve()
        config = json.loads((directory / 'gcn_config.json').read_text())
        frame = pd.read_csv(directory / 'gcn_scenarios.csv')
        if (config.get('completed_scenario_count') != 50 or len(frame) != 50
                or frame.scenario_seed.nunique() != 50
                or set(frame.scenario_seed) != set(config['seeds'])):
            raise ValueError(f'Incomplete or duplicate GCN part: {directory}')
        if sha256(config['checkpoint']) != config['checkpoint_sha256']:
            raise ValueError('GCN checkpoint changed')
        for audit in config['seed_audit'].values():
            if sha256(audit['training_log']) != audit['training_log_sha256']:
                raise ValueError('Training log changed after the evaluation audit')
            training = pd.read_csv(audit['training_log'], usecols=['scenario_seed'])
            if set(training.scenario_seed).intersection(frame.scenario_seed):
                raise ValueError('Training/test seed overlap')
        for key in ('checkpoint', 'checkpoint_sha256', 'architecture', 'aggregation_config',
                    'max_steps', 'device', 'torch_threads', 'float32_matmul_precision',
                    'deterministic_low_actions', 'metric_contract'):
            if configs and config[key] != configs[0][key]:
                raise ValueError(f'GCN parts have inconsistent settings: {key}')
        parts.append(frame)
        configs.append(config)
        sources.append({'directory': str(directory),
            'scenario_csv_sha256': sha256(directory / 'gcn_scenarios.csv'),
            'config_sha256': sha256(directory / 'gcn_config.json')})
    gcn = pd.concat(parts, ignore_index=True).sort_values('scenario_seed').reset_index(drop=True)
    reference_dir = args.reference_dir.resolve()
    xor = pd.read_csv(reference_dir / 'xorsgcn_scenarios.csv').sort_values('scenario_seed').reset_index(drop=True)
    reference_config = json.loads((reference_dir / 'xorsgcn_config.json').read_text())
    for frame in (gcn, xor):
        if len(frame) != 100 or frame.scenario_seed.nunique() != 100 or set(frame.scenario_seed) != set(range(3000, 3100)):
            raise ValueError('Expected exactly the same 100 unique seeds 3000..3099')
        if set(frame.checkpoint_episode) != {2208} or not (frame.steps == 200).all():
            raise ValueError('Unexpected checkpoint episode or simulation length')
        rates = frame.ev_success_count / (frame.ev_success_count + frame.ev_failure_count)
        np.testing.assert_allclose(rates, frame.ev_charge_success_ratio, rtol=0, atol=1e-15)
    if reference_config['max_steps'] != configs[0]['max_steps'] or reference_config['device'] != configs[0]['device']:
        raise ValueError('XOR reference evaluation settings differ')
    metrics = ['ev_charge_success_ratio', 'ev_success_count', 'ev_failure_count',
        'successful_ev_mcs_count', 'successful_ev_fcs_count', 'avg_mcs_profit', 'avg_ev_charging_delay_min']
    paired = gcn[['scenario_seed', *metrics]].merge(xor[['scenario_seed', *metrics]],
        on='scenario_seed', suffixes=('_gcn', '_xorsgcn'), validate='one_to_one')
    for metric in metrics:
        paired[metric + '_gcn_minus_xorsgcn'] = paired[metric + '_gcn'] - paired[metric + '_xorsgcn']
    difference = paired.ev_charge_success_ratio_gcn_minus_xorsgcn.to_numpy()
    rng = np.random.default_rng(20261016)
    bootstrap = difference[rng.integers(0, len(difference), size=(20000, len(difference)))].mean(1)
    statistics = {'paired_scenario_count': 100, 'GCN_wins': int((difference > 1e-12).sum()),
        'ties': int((abs(difference) <= 1e-12).sum()), 'XORSGCN_wins': int((difference < -1e-12).sum()),
        'success_rate_difference_percentage_points': float(difference.mean() * 100),
        'paired_bootstrap_95pct_interval_percentage_points': (np.quantile(bootstrap, [.025, .975]) * 100).tolist(),
        'bootstrap_note': 'Resamples fixed scenarios only; does not quantify variation across training seeds.'}
    for name, frame in (('gcn', gcn), ('xorsgcn', xor)):
        success, failure = int(frame.ev_success_count.sum()), int(frame.ev_failure_count.sum())
        statistics[name] = {'mean_scenario_success_rate': float(frame.ev_charge_success_ratio.mean()),
            'pooled_success_rate': success / (success + failure), 'success_count': success, 'failure_count': failure,
            'mean_mcs_success_count': float(frame.successful_ev_mcs_count.mean()),
            'mean_fcs_success_count': float(frame.successful_ev_fcs_count.mean()),
            'mean_profit_per_mcs': float(frame.avg_mcs_profit.mean())}
    combined = pd.concat((xor, gcn), ignore_index=True)
    summary = build_summary(combined)
    config = dict(configs[0])
    config.update(merged_at=datetime.now().astimezone().isoformat(timespec='seconds'),
        seeds=list(range(3000, 3100)), completed_scenario_count=100,
        comparison_scope='exactly_100_paired_fixed_scenarios', source_parts=sources,
        reference_scenarios_sha256=sha256(reference_dir / 'xorsgcn_scenarios.csv'),
        source_part_seed_audits=[c['seed_audit'] for c in configs])
    output.mkdir(parents=True, exist_ok=True)
    gcn.to_csv(output / 'gcn_scenarios.csv', index=False)
    xor.to_csv(output / 'xorsgcn_matched_scenarios.csv', index=False)
    build_summary(gcn).to_csv(output / 'gcn_summary.csv', index=False)
    summary.to_csv(output / 'paired_summary.csv', index=False)
    paired.to_csv(output / 'paired_scenarios.csv', index=False)
    for name, data in (('gcn_config.json', config), ('paired_statistics.json', statistics)):
        (output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(statistics, ensure_ascii=False, indent=2))
    print(f'Saved: {output}')


if __name__ == '__main__':
    main()
