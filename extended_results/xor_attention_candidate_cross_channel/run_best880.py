"""Replace the complete 35-scale +25-waiting grid using only Best880."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from protocol import (ROOT, HERE, EPISODE, MODEL, SEEDS, HORIZON, EV_COUNTS,
                      CHECKPOINT, CHECKPOINT_SHA256, now, sha, verify_sources,
                      read_csv, write_json)
from evaluate_best880 import source_paths, result_directory

MCS_COUNTS = (10, 20, 30, 40, 50)
SCALE_CASES = [(m, 300, None) for m in MCS_COUNTS] + [
    (m, n, None) for n in EV_COUNTS if n != 300 for m in MCS_COUNTS]
WAIT_CASES = [(m, 300, d) for d in (10, 15, 20, 25, 30) for m in MCS_COUNTS]


def validate_completed(case):
    m, n, delay = case
    folder = result_directory(m, n, delay)
    if not folder.exists():
        return False
    if not (folder / 'completed.json').is_file():
        raise RuntimeError('Partial cell needs inspection, not silent overwrite: ' + str(folder))
    manifest = json.loads((folder / 'manifest.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    done = json.loads((folder / 'completed.json').read_text())
    if (manifest['checkpoint_sha256'], manifest['checkpoint_episode'], manifest['seeds'],
            summary['checkpoint_episode'], summary['scenarios'], done['scenarios']) != (
            CHECKPOINT_SHA256, EPISODE, SEEDS, EPISODE, 100, 100):
        raise ValueError('Mixed or incomplete checkpoint result: ' + str(folder))
    if (manifest['test_counts'], summary['num_fcs'], summary['num_mcs'], summary['num_ev'],
            manifest['timeout']['maximum_charging_delay_min']) != (
            dict(fcs=5, mcs=m, ev=n), 5, m, n, 25 if delay is None else delay):
        raise ValueError('Wrong physical scale or timeout')
    rows = read_csv(folder / 'scenarios.csv')
    if [int(r['scenario_seed']) for r in rows] != SEEDS or any(
            int(r['checkpoint_episode']) != EPISODE or int(r['steps']) != HORIZON for r in rows):
        raise ValueError('Wrong per-scene result contract')
    return True


def execute(case):
    if validate_completed(case):
        print('REUSED_COMPLETED_BEST880 ' + str(case), flush=True)
        return
    m, n, delay = case
    command = [sys.executable, '-B', '-u', str(HERE / 'evaluate_best880.py'),
               '--mcs', str(m), '--evs', str(n)]
    if delay is not None:
        command += ['--timeout', str(delay)]
    label = f'm{m}_ev{n}' + (f'_timeout{delay}' if delay is not None else '')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    with (HERE / 'logs' / (label + '.log')).open('w') as stream:
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if not validate_completed(case):
        raise RuntimeError('Missing completion marker')
    print('FINISHED ' + label, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    lock = (HERE / '.best880.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_sources()
    (HERE / 'logs').mkdir(exist_ok=True)
    sources = {str(p.relative_to(ROOT)): sha(p) for p in source_paths()}
    snapshot = HERE / 'best880_source_snapshot'
    for p in source_paths():
        target = snapshot / p.relative_to(ROOT)
        if target.exists():
            if sha(target) != sha(p):
                raise ValueError('Best880 source snapshot drift')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(p.read_bytes())
    write_json(HERE / 'run_manifest.json', dict(started_at=now(), model=MODEL,
        checkpoint=str(CHECKPOINT), checkpoint_sha256=CHECKPOINT_SHA256,
        checkpoint_episode=EPISODE, seeds=SEEDS, max_steps=HORIZON,
        mcs_counts=MCS_COUNTS, ev_counts=EV_COUNTS, fcs=5,
        scale_cells=35, waiting_cells=25, scenarios=6000, workers=args.workers,
        device='cpu', greedy=True, source_sha256=sources, replaces_best800=True,
        waiting_timeout_minutes=[10, 15, 20, 25, 30],
        waiting_plot_matching_minutes=[5, 10, 15, 20, 25],
        automatic_followup=False, training=False))
    completed = 0
    try:
        for stage, cases in (('scale', SCALE_CASES), ('waiting', WAIT_CASES)):
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                jobs = {pool.submit(execute, case): case for case in cases}
                for future in as_completed(jobs):
                    try:
                        future.result()
                    except BaseException:
                        for pending in jobs:
                            pending.cancel()
                        raise
                    completed += 1
                    write_json(HERE / 'progress.json', dict(updated_at=now(), stage=stage,
                        completed_cells=completed, total_cells=60,
                        completed_scenarios=completed * 100, checkpoint_episode=EPISODE))
            if stage == 'scale':
                for script, extra in ((HERE / 'plot_results.py', ['--mcs-counts', *map(str, MCS_COUNTS)]),
                                      (HERE / 'plot_business_metrics.py', []),
                                      (ROOT / 'extended_results/comparison_among_models/plot_results.py', [])):
                    subprocess.run([sys.executable, '-B', str(script), *extra], cwd=ROOT, check=True)
                print('ALL35_SCALE_CELLS_COMPLETE', flush=True)
        subprocess.run([sys.executable, '-B', str(HERE / 'waiting_limit_sensitivity/plot_results.py')],
                       cwd=ROOT, check=True)
        verify_sources()
        if any(sha(ROOT / p) != digest for p, digest in sources.items()):
            raise ValueError('Evaluation source drift')
        removal = json.loads((HERE / 'replacement_manifest.json').read_text())
        if any(sha(ROOT / p) != digest for p, digest in removal['protected_sha256'].items()):
            raise ValueError('Protected Static/Random/training data changed')
        for case in SCALE_CASES + WAIT_CASES:
            assert validate_completed(case)
        refresh_path = ROOT / 'extended_results/plots_refresh_manifest.json'
        refresh = json.loads(refresh_path.read_text())
        refresh['policies'] = [HERE.name, 'Static', 'Random']
        refresh['outputs'][HERE.name] = {p.name: sha(p) for p in HERE.glob('*_vs_evs.*')
                                       if p.suffix in ('.png', '.svg')}
        for case in SCALE_CASES:
            for p in result_directory(case[0], case[1]).iterdir():
                if p.is_file():
                    refresh['protected_sha256'][str(p.relative_to(ROOT))] = sha(p)
        refresh.update(generated_at=now(), figures=18, image_files=36,
            xor_replacement='Best880 rerun complete', xor_checkpoint_episode=EPISODE,
            xor_checkpoint_sha256=CHECKPOINT_SHA256)
        write_json(refresh_path, refresh)
        done = dict(completed_at=now(), model=MODEL, checkpoint_episode=EPISODE,
            checkpoint_sha256=CHECKPOINT_SHA256, scale_cells=35, waiting_cells=25,
            cells=60, scenarios=6000, seeds=SEEDS, all_results_best880=True,
            old_best800_results_removed=True, protected_files_unchanged=True,
            image_formats=['png', 'svg'], training=False)
        write_json(HERE / 'completed.json', done)
        write_json(HERE / 'waiting_limit_sensitivity/completed.json', {
            **done, 'scope': 'waiting_limit_sensitivity', 'cells': 25, 'scenarios': 2500})
        print('ALL_BEST880_REPLACEMENT_COMPLETE', flush=True)
    except BaseException as exc:
        write_json(HERE / 'failed.json', dict(failed_at=now(), error=repr(exc),
            completed_cells=completed, checkpoint_episode=EPISODE))
        raise


if __name__ == '__main__':
    main()
