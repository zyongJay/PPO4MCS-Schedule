"""Evaluate the existing v15 Signed checkpoint with the same target audit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd

import analyze_random_vs_greedy as audit
from config import TOP_K_MCS_CANDIDATES


PROJECT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT = PROJECT_DIR / 'training_results_v15_outcome_reward' / 'model_episode_2000.pt'
OUTPUT_DIR = PROJECT_DIR / 'analysis_v15_vs_random_greedy_topk10'
POLICY = 'v15_signed_outcome_ep2000'
BASELINES = ('random-walk', 'greedy-emergency', 'greedy-maxneedpower')


def main():
    if TOP_K_MCS_CANDIDATES != 10:
        raise ValueError('Paired comparison requires current Top-K=10')
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audit.OUTPUT_DIR = OUTPUT_DIR
    audit.replay(POLICY, checkpoint_path=CHECKPOINT)
    for baseline in BASELINES:
        for suffix in ('steps', 'targets', 'matches', 'episodes'):
            source = PROJECT_DIR / 'analysis_random_vs_greedy' / f'{baseline}_{suffix}.csv'
            shutil.copy2(source, OUTPUT_DIR / source.name)
    policies = (POLICY,) + BASELINES
    audit.summarize(policies)
    audit_config_path = OUTPUT_DIR / 'audit_config.json'
    audit_config = json.loads(audit_config_path.read_text())
    audit_config.update({
        'policies': list(policies), 'workers': 1,
        'baseline_audits_reused': str(PROJECT_DIR / 'analysis_random_vs_greedy'),
        'all_success_failure_counts_reproduced': False,
        'baseline_success_failure_counts_previously_reproduced': True,
        'v15_success_failure_counts': 'new checkpoint evaluation in this run',
        'v15_previous_low_state_counts_compared': str(PROJECT_DIR / 'analysis_quasi_candidate_cost' / 'low_decision_quasi_counts.csv'),
    })
    audit_config_path.write_text(json.dumps(audit_config, indent=2), encoding='utf-8')
    mechanisms = pd.read_csv(OUTPUT_DIR / 'mechanism_summary.csv')
    all_rows = mechanisms[mechanisms.period == 'all'].set_index('policy')
    early = mechanisms[mechanisms.period == 'steps0_99'].set_index('policy')
    summary = []
    for policy in policies:
        episodes = pd.read_csv(OUTPUT_DIR / f'{policy}_episodes.csv')
        if 'ev_charge_success_ratio' in episodes:
            rates = episodes.ev_charge_success_ratio
        else:
            rates = episodes.success_count / (episodes.success_count + episodes.failure_count)
        summary.append({
            'policy': policy, 'scenario_count': len(episodes),
            'ev_charge_success_ratio': rates.mean(),
            'ev_charge_success_ratio_std': rates.std(ddof=0),
            'duplicate_target_rate_first100': early.loc[policy, 'duplicate_target_rate'],
            'target_persistence_rate': all_rows.loc[policy, 'target_persistence_rate'],
            'distinct_targets_per_episode': all_rows.loc[policy, 'distinct_targets_per_episode'],
        })
    pd.DataFrame(summary).to_csv(OUTPUT_DIR / 'four_metric_comparison.csv', index=False)
    training = json.loads((CHECKPOINT.parent / 'training_config.json').read_text())
    config = {
        'checkpoint': str(CHECKPOINT),
        'checkpoint_sha256': hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        'architecture': 'v15_signed_graph', 'checkpoint_episode': 2000,
        'training_quasi_candidate_capacity': training.get('serve_quasi_topk_capacity'),
        'inference_top_k': TOP_K_MCS_CANDIDATES,
        'seeds': list(range(1001, 1021)), 'max_steps': 200,
        'device': 'cpu', 'torch_threads': 1,
        'low_inference': 'eval mode, deterministic argmax, no target reservations',
        'baseline_audits_reused': str(PROJECT_DIR / 'analysis_random_vs_greedy'),
        'rates': 'ratio of summed event counts across the 20 scenarios',
        'success_rate': 'mean of per-scenario success/(success+failure)',
        'model_retrained': False,
        'voluntary_stay_retained': True,
    }
    (OUTPUT_DIR / 'evaluation_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
