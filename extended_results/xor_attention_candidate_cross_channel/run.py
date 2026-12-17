"""Validate, reuse300, evaluate four other sizes, check pairing, then plot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from protocol import (ROOT, HERE, REFERENCE, CHECKPOINT, SEEDS, EV_COUNTS,
                      directory, now, sha, verify_sources, read_csv, write_csv, write_json,
                      summarize)


def execute(evs, check=False):
    command = [sys.executable, '-B', '-u', str(HERE / 'evaluate_scale.py'), '--evs', str(evs)]
    if check:
        command.append('--check')
    environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    log = HERE / ('validation' if check else 'logs') / f'ev_{evs}.log'
    log.parent.mkdir(exist_ok=True)
    with log.open('x') as stream:
        subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    print(('VALIDATED ' if check else 'FINISHED ') + str(evs), flush=True)


def reuse_reference():
    output = directory(300)
    output.mkdir(exist_ok=False)
    rows = read_csv(REFERENCE / 'scenarios.csv')
    if [int(r['scenario_seed']) for r in rows] != SEEDS:
        raise ValueError('Historical seed mismatch')
    if any(int(r['checkpoint_episode']) != 800 or int(r['steps']) != 200 for r in rows):
        raise ValueError('Historical episode or horizon mismatch')
    for row in rows:
        row.update(num_fcs=5, num_mcs=10, num_ev=300)
    write_csv(output / 'scenarios.csv', rows)
    original = json.loads((REFERENCE / 'summary.json').read_text())
    metadata = {'policy','checkpoint_kind','checkpoint_episode','scenarios'}
    metrics = [k for k in original if k not in metadata and not k.endswith('_std_across_scenarios')]
    summary = summarize(rows, metrics)
    for metric in metrics:
        if abs(summary[metric] - original[metric]) > 1e-10:
            raise ValueError('Copied reference summary differs: ' + metric)
    write_json(output / 'summary.json', summary)
    write_csv(output / 'summary.csv', [summary])
    write_json(output / 'manifest.json', dict(reused=True, copied_at=now(),
        source=str(REFERENCE), checkpoint=str(CHECKPOINT), checkpoint_sha256=sha(CHECKPOINT),
        checkpoint_episode=800, seeds=SEEDS, max_steps=200, test_counts=dict(fcs=5,mcs=10,ev=300),
        normalization='original_training_references', reference_parity='validation/ev_300.json',
        source_files={p:sha(REFERENCE/p) for p in ('summary.json','scenarios.csv','manifest.json','completed.json')}))
    write_json(output / 'completed.json', dict(reused=True,scenarios=100,checkpoint_episode=800,completed_at=now()))


def check_pairing():
    groups = {}
    for evs in (100, 200, 400, 500):
        identities = json.loads((directory(evs) / 'scene_identities.json').read_text())
        if [r['scenario_seed'] for r in identities] != SEEDS:
            raise ValueError('Scene identity seed mismatch')
        groups[evs] = identities
    for index, seed in enumerate(SEEDS):
        for a, b in ((100,200),(200,400),(400,500)):
            left, right = groups[a][index], groups[b][index]
            for key in ('mcs_positions_sha256','fcs_positions_sha256',f'ev_prefix_{a}_sha256'):
                if left[key] != right[key]:
                    raise ValueError(f'Exogenous scenario mismatch:seed{seed},sizes{a}/{b},key{key}')
    # The300-size reference itself is checked for exact historical business
    # metrics and physical identity in validation/ev_300.json, without rerun100.
    checked = json.loads((HERE / 'validation/ev_300.json').read_text())
    identity = checked['exogenous_identity']
    for evs in (400,500):
        for key in ('mcs_positions_sha256','fcs_positions_sha256','ev_prefix_300_sha256'):
            if identity[key] != groups[evs][0][key]:
                raise ValueError('300-size reference/prefix mismatch')
    write_json(HERE / 'pairing_audit.json', dict(passed=True, seeds=SEEDS,
        provider_placements_equal=True, shared_EV_prefixes_equal=True,
        reference300_first_scene_equal=True, initial_matching_may_differ=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(1,2,4), default=4)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    verify_sources()
    if any(directory(n).exists() for n in EV_COUNTS):
        raise FileExistsError('Existing results: do not overwrite automatically')
    if not args.check_only:
        write_json(HERE / 'run_manifest.json', dict(started_at=now(), workers=args.workers,
            checkpoint=str(CHECKPOINT), checkpoint_sha256=sha(CHECKPOINT),
            checkpoint_episode=800, fcs=5,mcs=10,ev_counts=EV_COUNTS,seeds=SEEDS,
            device='cpu', normalization='frozen_training_references',
            automatic_followup=False))
    # A completed check-only pass can be reused; every worker still verifies
    # all shared/checkpoint sources before loading and again after evaluation.
    for n in (300,100,200,400,500):
        validation = HERE / 'validation' / f'ev_{n}.json'
        if validation.exists():
            if not json.loads(validation.read_text())['passed']:
                raise ValueError('Invalid saved preflight')
        else:
            execute(n, check=True)
    if args.check_only:
        return
    reuse_reference()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute, (100,200,400,500)))
    check_pairing()
    subprocess.run([sys.executable,'-B',str(HERE / 'plot_results.py')],cwd=ROOT,check=True)
    verify_sources()
    write_json(HERE / 'completed.json', dict(completed_at=now(),sizes=list(EV_COUNTS),
        scenarios_per_size=100,reused_ev300=True,checkpoint_episode=800,pairing_passed=True))
    print('ALL_COMPLETE ' + str(HERE),flush=True)


if __name__ == '__main__':
    from run_best880 import main as best880_main
    best880_main()
