"""Add seeds4200-4299 without rerunning or changing the completed200 scenes."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import evaluate_latest200 as original
import numpy as np
import torch

shared, NAME = original.shared, original.NAME
PREVIOUS = original.HERE / 'results/evaluation_latest1500_seeds4000_4199_20261025'
NEW_SEEDS = list(range(4200, 4300))
ALL_SEEDS = list(range(4000, 4300))


def read(path, expected=None):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if expected is not None:
        assert [int(r['scenario_seed']) for r in rows] == expected
        assert all(int(r['steps']) == 200 and int(r['checkpoint_episode']) == 1500 for r in rows)
    return rows


def resolve():
    context, _ = original.resolve()
    previous = json.loads((PREVIOUS / 'manifest.json').read_text())
    assert json.loads((PREVIOUS / 'completed.json').read_text())['scenarios'] == 200
    assert previous['seeds'] == list(range(4000, 4200)) and previous['device'] == 'cuda' and previous['greedy']
    assert previous['checkpoint_sha256'] == context['sha256']
    assert previous['reward'] == asdict(context['cfg'].reward)
    assert previous['evaluator_sha256'] == shared.sha256(original.__file__)
    assert previous['shared_evaluator_sha256'] == shared.sha256(shared.__file__)
    assert set(NEW_SEEDS).isdisjoint(range(context['cfg'].seed, context['cfg'].seed + context['cfg'].episodes))
    assert set(NEW_SEEDS).isdisjoint(range(context['cfg'].eval_seed, context['cfg'].eval_seed + context['cfg'].eval_count))
    read(PREVIOUS / NAME / 'scenarios.csv', previous['seeds'])
    return context


def combine(output, context, input_hashes):
    for name, digest in input_hashes.items():
        assert shared.sha256(PREVIOUS / NAME / name) == digest, 'Previous result changed'
    old = read(PREVIOUS / NAME / 'scenarios.csv', list(range(4000, 4200)))
    new = read(output / NAME / 'scenarios.csv', NEW_SEEDS)
    merged = old + new
    assert [int(r['scenario_seed']) for r in merged] == ALL_SEEDS
    assert len({int(r['scenario_seed']) for r in merged}) == 300
    assert all(abs(float(r['reward_reconcile_error'])) < 1e-8 for r in merged)
    assert all(int(float(r.get('teacher_queries', 0))) == 0 for r in merged)
    assert list(old[0]) == list(new[0])
    combined = output / 'combined_300' / NAME
    combined.mkdir(parents=True, exist_ok=False)
    shared.append_csv(combined / 'scenarios.csv', merged)
    per_mcs = read(PREVIOUS / NAME / 'mcs_rewards.csv') + read(output / NAME / 'mcs_rewards.csv')
    reward_groups = {}
    for r in per_mcs:
        seed, mcs = int(r['scenario_seed']), int(r['mcs_id'])
        group = reward_groups.setdefault(seed, {})
        assert mcs not in group, 'Duplicate per-MCS record'
        group[mcs] = float(r['reward'])
    assert sorted(reward_groups) == ALL_SEEDS
    expected_mcs = set(reward_groups[ALL_SEEDS[0]])
    for r in merged:
        group = reward_groups[int(r['scenario_seed'])]
        assert set(group) == expected_mcs
        assert abs(np.mean(list(group.values())) - float(r['local_return_per_mcs'])) < 1e-9
    shared.append_csv(combined / 'mcs_rewards.csv', per_mcs)
    splits = [('previous_200', old), ('additional_100', new), ('all_300', merged),
              ('not_used_for_validation_284', [r for r in merged if int(r['scenario_seed']) >= 4016])]
    summaries = []
    for split, rows in splits:
        summaries.append(dict(split=split, policy=NAME, checkpoint_episode=1500, scenarios=len(rows),
            seed_first=int(rows[0]['scenario_seed']), seed_last=int(rows[-1]['scenario_seed']),
            **{key: float(np.mean([float(r[key]) for r in rows])) for key in shared.METRICS}))
    shared.append_csv(output / 'summary.csv', summaries)
    (output / 'summary.json').write_text(json.dumps(dict(summary=summaries), indent=2))
    lines = ['# XOR-Attention latest1500: expanded300 fixed scenarios', '',
        'Only seeds4200-4299 are newly evaluated on GPU; completed4000-4199 records are reused unchanged.',
        'Same immutable latest1500 checkpoint, argmax,200 steps, local_outcome_v1, source and dataset checks.',
        'New100 seeds overlap neither training nor validation; all300 exclude training seeds.',
        'Separate284-scene split excludes validation seeds4000-4015.',
        'Combined raw scenario and per-MCS ledgers are in combined_300/xor_attention_latest/.',
        'Use scenario_seed as unique ID; episode is the original within-batch evaluation index.',
        'Success is scene-mean success/(success+failure), not treating unresolved EVs as failures.',
        'No other checkpoint is rerun. Do not compare the300-scene mean directly with200-scene controls.', '',
        '| Split | Scenes | Success | Delay/min | Net profit | Reward/MCS | MCS/FCS successes |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in summaries:
        lines.append(f"| {r['split']} | {r['scenarios']} | {r['charge_success_rate']:.4%} | "
            f"{r['avg_ev_charging_delay_min']:.4f} | {r['total_ev_charging_net_profit']:.2f} | "
            f"{r['local_return_per_mcs']:.4f} | {r['mcs_success_count']:.2f}/{r['fcs_success_count']:.2f} |")
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    assert shared.sha256(context['path']) == context['sha256']
    (output / 'completed.json').write_text(json.dumps(dict(scenarios=300, newly_evaluated=100,
        checkpoint_episode=1500, seed_first=4000, seed_last=4299, old_results_unchanged=True,
        combined_scenarios_sha256=shared.sha256(combined / 'scenarios.csv'),
        completed_at=datetime.now().astimezone().isoformat()), indent=2))
    print(json.dumps(dict(status='COMPLETE', summary=summaries), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    context = resolve()
    if args.check_only:
        print(json.dumps(dict(checkpoint_episode=context['episode'], new_seeds=[4200, 4299],
            combined_seeds=[4000, 4299], checkpoint_unchanged=True)))
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    input_hashes = {name: shared.sha256(PREVIOUS / NAME / name) for name in ('scenarios.csv', 'mcs_rewards.csv')}
    manifest = dict(new_seeds=NEW_SEEDS, combined_seeds=ALL_SEEDS, device='cuda', greedy=True, steps=200,
        checkpoint=str(context['path']), checkpoint_sha256=context['sha256'], checkpoint_episode=1500,
        reward=asdict(context['cfg'].reward), previous=str(PREVIOUS), previous_file_sha256=input_hashes,
        previous_manifest_sha256=shared.sha256(PREVIOUS / 'manifest.json'),
        evaluator_sha256=shared.sha256(__file__), original_evaluator_sha256=shared.sha256(original.__file__),
        shared_evaluator_sha256=shared.sha256(shared.__file__),
        started_at=datetime.now().astimezone().isoformat())
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    shared.run_one(dict(name=NAME), context, output, 'cuda', NEW_SEEDS, False)
    combine(output, context, input_hashes)


if __name__ == '__main__':
    main()
