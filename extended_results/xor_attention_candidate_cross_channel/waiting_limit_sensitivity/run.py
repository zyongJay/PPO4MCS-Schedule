"""Validate then run all25 cells with2 independent CPU workers; plot success only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
from settings import (CODE, ROOT, MODEL, CHECKPOINT, SEEDS, HORIZON, MCS_COUNTS,
                      DELAYS, EVS, now, sha, verify_sources, write_json,
                      source_paths, result_directory)

CASES = [(m, d) for d in DELAYS for m in MCS_COUNTS]


def execute(case, check=False):
    mcs, delay = case
    command = [sys.executable, '-B', '-u', str(CODE / 'evaluate_delay.py'),
               '--mcs', str(mcs), '--delay', str(delay)]
    if check:
        command.append('--check')
    label = ('check_' if check else '') + f'm{mcs}_delay{delay}'
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    with (CODE / 'logs' / (label + '.log')).open('x') as stream:
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    print(('VALIDATED ' if check else 'FINISHED ') + label, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(1,2,4), default=2)
    args = parser.parse_args()
    lock = (CODE / '.run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_sources()
    if any(result_directory(m,d).exists() for m,d in CASES):
        raise FileExistsError('Delay sweep outputs already exist; do not overwrite')
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in source_paths()}
    protected = {str(p.relative_to(ROOT)): sha(p) for m in MCS_COUNTS
                 for p in (MODEL / f'result_5_{m}_{EVS}').iterdir() if p.is_file()}
    snapshot = CODE / 'source_snapshot'
    snapshot.mkdir(exist_ok=False)
    for p in source_paths():
        dest = snapshot / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    (CODE / 'logs').mkdir(exist_ok=True)
    write_json(CODE / 'run_manifest.json', dict(started_at=now(),
        checkpoint=str(CHECKPOINT), checkpoint_sha256=sha(CHECKPOINT), checkpoint_episode=800,
        mcs_counts=MCS_COUNTS, ev_count=EVS, fcs_count=5, deadlines_min=DELAYS,
        scenarios_per_cell=100, total_cells=25, total_scenarios=2500, seeds=SEEDS,
        max_steps=HORIZON, device='cpu', workers=args.workers, training=False,
        original_actual_timeout_min=25, charge_cap_kwh=40, training_feature_scales_frozen=True,
        source_sha256=hashes, original_results_sha256=protected, automatic_followup=False,
        plot_only='charge_success_rate', horizontal_axis='Maximum charging delay(min)',
        legend='MCS count'))
    # First prove exact reproduction of the original deadline for every MCS size.
    checks = [(m,25) for m in MCS_COUNTS] + [(m,d) for m,d in CASES if d != 25]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda case: execute(case, check=True), checks))
    print('ALL25_PREFLIGHTS_PASSED; STARTING2500_SCENARIOS', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute, CASES))
    verify_sources()
    if any(sha(ROOT / p) != digest for p,digest in {**hashes, **protected}.items()):
        raise ValueError('Sources or pre-existing results changed')
    subprocess.run([sys.executable, '-B', str(CODE / 'plot_results.py')], cwd=ROOT, check=True)
    write_json(CODE / 'completed.json', dict(completed_at=now(), cells=25, scenarios=2500,
        checkpoint_episode=800, exogenous_scenarios_paired=True, original_results_unchanged=True,
        original25_minute_metrics_reproduced=True, plot_only='charge_success_rate',
        image_formats=['png','svg']))
    print('ALL_WAITING_LIMIT_TESTS_COMPLETE', flush=True)


if __name__ == '__main__':
    from run_best880 import main as best880_main
    best880_main()
