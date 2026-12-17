"""Detached25-cell EV-energy sensitivity, independent of the running size suite."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
from settings import (CODE, ROOT, MODEL, EPISODE, CHECKPOINT_SHA256, SEEDS,
                      HORIZON, MEANS, DEVIATIONS, COUNTS, directory, now,
                      sha, verify_sources, write_json, source_paths)


def execute(case, check=False):
    mean, deviation = case
    out = directory(mean, deviation)
    if not check and out.exists():
        raise FileExistsError('Refuse to overwrite an existing sensitivity cell')
    command = [sys.executable, '-B', '-u', str(CODE / 'evaluate.py'),
               '--mean', str(mean), '--std', str(deviation)]
    if check:
        command.append('--check')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    log = CODE / 'logs' / (('check_' if check else '') + f'mean{mean}_std{deviation}.log')
    with log.open('x') as stream:
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print(('VALIDATED ' if check else 'FINISHED ') + str(case), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    lock = (CODE / '.run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_sources()
    preflight = json.loads((CODE / 'preflight.json').read_text())
    if not preflight['passed'] or preflight['checkpoint_sha256'] != CHECKPOINT_SHA256:
        raise ValueError('Native baseline preflight is missing or invalid')
    cases = [(40, 16)] + [(m, d) for m in MEANS for d in DEVIATIONS if (m, d) != (40, 16)]
    if any(directory(m, d).exists() for m, d in cases):
        raise FileExistsError('Existing grid outputs; do not silently mix runs')
    (CODE / 'logs').mkdir(exist_ok=True)
    sources = {str(p.relative_to(ROOT)): sha(p) for p in source_paths()}
    snapshot = CODE / 'source_snapshot'
    snapshot.mkdir(exist_ok=False)
    for p in source_paths():
        target = snapshot / p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(p.read_bytes())
    write_json(CODE / 'run_manifest.json', dict(started_at=now(), model=MODEL,
        checkpoint_episode=EPISODE, checkpoint_sha256=CHECKPOINT_SHA256,
        counts=COUNTS, means=MEANS, stds=DEVIATIONS, cells=25, scenarios=2500,
        seeds=SEEDS, max_steps=HORIZON, workers=args.workers, device='cpu', greedy=True,
        paired_scenes_sha256=sha(CODE / 'paired_scenes.json'), source_sha256=sources,
        no_training=True, automatic_followup=False, existing_size_suite_untouched=True))
    completed = 0
    try:
        for case in ((30, 16), (50, 8)):
            execute(case, check=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(execute, case) for case in cases]
            for future in as_completed(jobs):
                try:
                    future.result()
                except BaseException:
                    for pending in jobs:
                        pending.cancel()
                    raise
                completed += 1
                write_json(CODE / 'progress.json', dict(updated_at=now(), completed_cells=completed,
                    total_cells=25, completed_scenarios=completed * 100,
                    checkpoint_episode=EPISODE))
        subprocess.run([sys.executable, '-B', str(CODE / 'plot_results.py')], cwd=ROOT, check=True)
        verify_sources()
        if any(sha(ROOT / p) != digest for p, digest in sources.items()):
            raise ValueError('Sensitivity sources changed while running')
        write_json(CODE / 'completed.json', dict(completed_at=now(), cells=25, scenarios=2500,
            checkpoint_episode=EPISODE, checkpoint_sha256=CHECKPOINT_SHA256,
            counts=COUNTS, all_business_metrics_saved=True,
            original_generation_and_native_baseline_verified=True,
            paired_standard_normal_samples=True, image_formats=['png', 'svg']))
        print('ALL_EV_ENERGY_SENSITIVITY_TESTS_COMPLETE', flush=True)
    except BaseException as exc:
        write_json(CODE / 'failed.json', dict(failed_at=now(), error=repr(exc), completed_cells=completed))
        raise


if __name__ == '__main__':
    main()
