"""Evaluate XOR-Attention latest on the established200 fixed scenarios."""
import argparse
from dataclasses import asdict
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.candidate_rank_short_horizon_local_outcome_v3.evaluation import evaluate_ep2000 as shared
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location('xor_attention_training', HERE / 'train.py')
train = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = train
spec.loader.exec_module(train)
from xa_model import Agent
from xa_rollout import collect
import numpy as np
import torch

NAME = 'xor_attention_latest'
SEEDS = list(range(4000, 4200))
REFERENCE = ROOT / ('experiments/xorsgcn_ppo_only_local_outcome_v1/results/'
                    'evaluation_best_latest1500_seeds4000_4199_20261022')


def resolve():
    run = HERE / 'results/formal'
    checkpoint = run / 'checkpoints/latest_model.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    meta = payload['metadata']
    assert payload['version'] == Agent.VERSION
    assert meta['episode'] == json.loads((run / 'completed.json').read_text())['episode'] == 1500
    assert meta['source_sha256'] == train.source_hashes(), 'Training source changed'
    data = dict(meta['config']); data['reward'] = shared.RewardConfig(**data['reward'])
    cfg = train.Config(**data); train.validate_config(cfg)
    assert cfg.max_steps == 200 and cfg.auxiliary_objective == 'none'
    assert set(SEEDS).isdisjoint(range(cfg.seed, cfg.seed + cfg.episodes))
    saved = json.loads((run / 'config.json').read_text())
    assert shared.sha256(saved['dataset']['path']) == saved['dataset']['sha256']
    zero = json.loads((REFERENCE / 'manifest.json').read_text())
    assert json.loads((REFERENCE / 'completed.json').read_text())['scenarios'] == 200
    six_dir = Path(zero['reference'])
    six = json.loads((six_dir / 'manifest.json').read_text())
    assert json.loads((six_dir / 'completed.json').read_text())['scenarios'] == 200
    references = {}
    for directory, manifest in ((REFERENCE, zero), (six_dir, six)):
        assert manifest['seeds'] == SEEDS and manifest['greedy'] and manifest['device'] == 'cuda'
        assert manifest['reward'] == asdict(cfg.reward)
        for name, item in manifest['checkpoints'].items():
            assert item['dataset_sha256'] == saved['dataset']['sha256']
            assert shared.sha256(item['path']) == item['sha256']
            old = torch.load(item['path'], map_location='cpu', weights_only=False)['metadata']['source_sha256']
            assert all(meta['source_sha256'][k] == old[k] for k in old.keys() & meta['source_sha256'].keys()), 'Shared training/physics source differs'
            rows = directory / name / 'scenarios.csv'
            references[name] = dict(checkpoint=item, rows=rows, rows_sha256=shared.sha256(rows))
    context = dict(path=checkpoint, sha256=shared.sha256(checkpoint), episode=1500,
                   cfg=cfg, Agent=Agent, collect=collect)
    return context, references


def read_rows(path):
    return shared.read_rows(path)


def summarize(output, context, references):
    rows = {NAME: read_rows(output / NAME / 'scenarios.csv')}
    for name, reference in references.items():
        assert shared.sha256(reference['rows']) == reference['rows_sha256']
        rows[name] = read_rows(reference['rows'])
    for name, batch in rows.items():
        for mine, reference in zip(batch, rows[NAME]):
            for key in ('scenario_seed', 'initial_graph_sha256', 'initial_success_count', 'initial_failure_count'):
                assert mine[key] == reference[key], (name, key)
            assert abs(float(mine['reward_reconcile_error'])) < 1e-8
            assert int(float(mine.get('teacher_queries', 0))) == 0
    summaries, differences = [], []
    for split, lower in (('all_200', 4000), ('not_used_for_validation_184', 4016)):
        selected = {n: [r for r in batch if int(r['scenario_seed']) >= lower] for n, batch in rows.items()}
        for name, batch in selected.items():
            summaries.append(dict(split=split, policy=name, checkpoint_episode=int(batch[0]['checkpoint_episode']),
                scenarios=len(batch), result_reused=name != NAME,
                **{k: float(np.mean([float(r[k]) for r in batch])) for k in shared.METRICS}))
        for name in references:
            for key in shared.METRICS:
                delta = [float(a[key]) - float(b[key]) for a, b in zip(selected[NAME], selected[name])]
                differences.append(dict(split=split, contrast=NAME + '-' + name, metric=key, **shared.paired_ci(delta)))
    shared.append_csv(output / 'summary.csv', summaries)
    shared.append_csv(output / 'paired_differences.csv', differences)
    (output / 'summary.json').write_text(json.dumps(dict(summary=summaries, paired_differences=differences), indent=2))
    lines = ['# XOR-Attention latest1500:200 fixed scenarios', '',
        'Fresh GPU argmax inference, seeds4000-4199,200 steps, identical local_outcome_v1 reward.',
        'No training, auxiliary labels or parameter updates. Other8 rows reuse completed GPU evaluations.',
        'Checkpoint, dataset, shared training/physics sources and initial graph hashes verified.',
        'Seeds4000-4015 were validation scenes; the separate184-scene split excludes them.',
        'Success is scene mean of success/(success+failure), unresolved EVs excluded.',
        'Net profit excludes FCS-MCS internal recharge sales and deducts MCS nonservice movement costs.',
        'Reward/MCS is undiscounted Low ledger reward / all MCS; provider counts include initial matches.',
        'XOR model training budgets1500; Mean-GCN3500. CIs measure scene, not training-seed uncertainty.', '']
    for split in ('all_200', 'not_used_for_validation_184'):
        lines += [f'## {split}', '',
            '| Model | Episode | Success | Delay/min | Net profit | Reward/MCS | MCS/FCS successes |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in (r for r in summaries if r['split'] == split):
            lines.append(f"| {r['policy']} | {r['checkpoint_episode']} | {r['charge_success_rate']:.4%} | "
                f"{r['avg_ev_charging_delay_min']:.4f} | {r['total_ev_charging_net_profit']:.2f} | "
                f"{r['local_return_per_mcs']:.4f} | {r['mcs_success_count']:.2f}/{r['fcs_success_count']:.2f} |")
        lines += ['', '| Contrast | Metric | Difference | Paired95% bootstrap CI |', '| --- | --- | ---: | --- |']
        for d in differences:
            if d['split'] == split and d['metric'] in ('charge_success_rate', 'total_ev_charging_net_profit', 'local_return_per_mcs'):
                lines.append(f"| {d['contrast']} | {d['metric']} | {d['mean']:+.6f} | [{d['low']:+.6f}, {d['high']:+.6f}] |")
        lines += ['']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    assert shared.sha256(context['path']) == context['sha256']
    (output / 'completed.json').write_text(json.dumps(dict(scenarios=200, policy=NAME,
        checkpoint_episode=1500, initial_graphs_equal=True,
        completed_at=datetime.now().astimezone().isoformat()), indent=2))
    print(json.dumps(dict(status='COMPLETE', output=str(output),
                         result=[r for r in summaries if r['policy'] == NAME]), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    context, references = resolve()
    if args.check_only:
        print(json.dumps(dict(checkpoint=str(context['path']), episode=context['episode'],
            seeds=[SEEDS[0], SEEDS[-1]], reference_count=len(references), shared_sources_equal=True)))
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    manifest = dict(seeds=SEEDS, greedy=True, device='cuda', steps=200, checkpoint_episode=1500,
        checkpoint=str(context['path']), checkpoint_sha256=context['sha256'],
        reward=asdict(context['cfg'].reward), validation_seed_overlap=list(range(4000, 4016)),
        references={n: dict(rows=str(r['rows']), rows_sha256=r['rows_sha256'], checkpoint=r['checkpoint'])
                    for n, r in references.items()}, evaluator_sha256=shared.sha256(__file__),
        shared_evaluator_sha256=shared.sha256(shared.__file__),
        started_at=datetime.now().astimezone().isoformat())
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    shared.run_one(dict(name=NAME), context, output, 'cuda', SEEDS, False)
    summarize(output, context, references)


if __name__ == '__main__':
    main()
