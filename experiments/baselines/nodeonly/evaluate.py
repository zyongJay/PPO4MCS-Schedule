"""NodeOnly business-only evaluation on the fixed scenes4100..4199."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.baselines.nodeonly import bootstrap
import numpy as np
import torch
from experiments.baselines.nodeonly.inference import InferenceAgent, InferenceEngine
from experiments.baselines.nodeonly.train import source_hashes
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.common.evaluation import (FIXED_SEEDS, METRICS, validate_scenes,
                                                     sha256, append_csv, write_json, now)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=('best', 'latest', 'both'), default='both')
    p.add_argument('--run-dir', type=Path, default=bootstrap.HERE / 'results/formal')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--limit', type=int, default=100)
    p.add_argument('--purpose', choices=('formal', 'smoke'), default='formal')
    p.add_argument('--output-dir', type=Path)
    a = p.parse_args(argv)
    if not 1 <= a.limit <= 100:
        p.error('limit must be in1..100')
    seeds = list(FIXED_SEEDS[:a.limit]); validate_scenes(seeds, 200, a.purpose)
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tag = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    output = (a.output_dir or bootstrap.HERE / f'results/evaluation_{a.kind}_seeds4100_{seeds[-1]}_{tag}').resolve()
    if not output.is_relative_to((bootstrap.HERE / 'results').resolve()):
        p.error('Keep results in nodeonly/results')
    hashes = source_hashes()
    kinds = ('best', 'latest') if a.kind == 'both' else (a.kind,)
    contexts = {}
    dataset = __import__('json').loads((a.run_dir / 'config.json').read_text())['dataset']
    if sha256(dataset['path']) != dataset['sha256']:
        raise ValueError('Dataset changed')
    for kind in kinds:
        path = (a.run_dir / 'checkpoints' / f'{kind}_model.pt').resolve()
        agent, meta = InferenceAgent.load(path, a.device)
        if meta['source_sha256'] != hashes:
            raise ValueError('Source differs from trained checkpoint')
        contexts[kind] = dict(path=path, sha=sha256(path), agent=agent, meta=meta)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'manifest.json', dict(seeds=seeds, max_steps=200, purpose=a.purpose,
        greedy=True, graph_aggregation=False, critic_forward=False, reward_computation=False,
        source_sha256=hashes, dataset=dataset,
        checkpoints={k: dict(path=str(v['path']), sha256=v['sha'], episode=v['meta']['episode']) for k,v in contexts.items()}))
    initial_hashes = {}
    for kind, ctx in contexts.items():
        rows = []
        for seed in seeds:
            e = InferenceEngine(seed, 200); scene_hash = initial_world_hash(e.world)
            if seed in initial_hashes and initial_hashes[seed] != scene_hash:
                raise RuntimeError('Initial scene mismatch')
            initial_hashes[seed] = scene_hash
            while not e.execute(e.prepare(ctx['agent'])):
                pass
            final = e.current
            providers = {t: sum(ev.is_charged and ev.charge_provider_type == t for ev in e.world.EVs) for t in ('MCS','FCS')}
            row = dict(policy=f'nodeonly_{kind}', checkpoint_episode=ctx['meta']['episode'],
                scenario_seed=seed, steps=e.step, initial_world_sha256=scene_hash, **final,
                mcs_success_count=providers['MCS'], fcs_success_count=providers['FCS'],
                active_unresolved_count=sum(ev.is_active for ev in e.world.EVs),
                normal_ev_count=sum(ev.is_normal for ev in e.world.EVs))
            append_csv(output / f'{kind}_scenarios.csv', [row]); rows.append(row)
        summary = dict(policy=f'nodeonly_{kind}', checkpoint_episode=ctx['meta']['episode'], scenarios=len(rows))
        for key in METRICS:
            summary[key] = float(np.mean([r[key] for r in rows]))
            summary[key + '_std_across_scenarios'] = float(np.std([r[key] for r in rows], ddof=0))
        append_csv(output / 'summary.csv', [summary])
        print(summary, flush=True)
        if sha256(ctx['path']) != ctx['sha']:
            raise RuntimeError('Checkpoint changed during evaluation')
    if source_hashes() != hashes or sha256(dataset['path']) != dataset['sha256']:
        raise RuntimeError('Source/data changed during evaluation')
    write_json(output / 'completed.json', dict(completed_at=now(), kinds=list(kinds), scenarios=len(seeds)))

if __name__ == '__main__':
    main()
