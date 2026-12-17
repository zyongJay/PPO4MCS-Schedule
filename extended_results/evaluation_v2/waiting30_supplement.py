"""Add only max matching wait30 to the Best880 MCS-count experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.dont_write_bytecode = True
from protocol import (CODE, EXT, ROOT, OURS, MCSS, SEEDS, ENTRIES, METRIC_VERSION,
                      case, folder, key, views, now, sha, read_csv, write_json, source_hashes)

JOB = OURS/'metrics_v2/waiting/extension_wait30'


def completed(c):
    path = folder(c)
    if not (path/'completed.json').is_file(): return False
    done = json.loads((path/'completed.json').read_text())
    manifest = json.loads((path/'manifest.json').read_text())
    return (done['case'] == c and done['scenarios'] == 100
            and done.get('metric_version') == METRIC_VERSION
            and manifest['checkpoint_sha256'] == ENTRIES['XORSGAT']['checkpoint_sha256']
            and [int(r['scenario_seed']) for r in read_csv(path/'scenarios.csv')] == SEEDS)


def execute(c):
    if completed(c): return
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    with (JOB/'logs'/(key(c)+'.log')).open('a') as stream:
        stream.write('\nATTEMPT_STARTED '+now()+'\n'); stream.flush()
        subprocess.run([sys.executable, '-B', '-u', str(CODE/'worker.py'),
                        '--case-json', json.dumps(c)], cwd=ROOT, env=env,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    if not completed(c): raise RuntimeError('Wait30 cell incomplete')


def refresh_plots():
    subprocess.run([sys.executable, '-B', str(CODE/'plot.py'), '--group', 'waiting'],
                   cwd=ROOT, check=True)
    # Normalize this cost figure only. Never change other experiment groups.
    spec = importlib.util.spec_from_file_location('wait30_average_cost', EXT/'average_mcs_cost.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    target = next(v for v in module.targets() if v['name'] == 'v2_waiting')
    protected = {}
    module.render(target, protected, {})
    if any(module.sha(module.BASE/p) != digest for p, digest in protected.items()):
        raise ValueError('Cost rendering changed raw cell data')
    manifest = json.loads((OURS/'metrics_v2/waiting/waiting_plots_manifest.json').read_text())
    assert len(manifest['case_directories']) == 30
    assert all(len(xs) == 6 for xs in manifest['metrics']['charge_success_rate']['values'].values())
    assert 'avg_mcs_movement_cost' in manifest['metrics']


def coordinator(workers):
    JOB.mkdir(parents=True, exist_ok=True); (JOB/'logs').mkdir(exist_ok=True)
    lock = (JOB/'.run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    cases = [case(mcs=m, wait=30) for m in MCSS]
    historical = [c for c in views()['waiting'] if c['wait'] < 30]
    if not all(completed(c) for c in historical):
        raise ValueError('Previous waiting cells are not complete')
    sources = source_hashes()
    sources[str((EXT/'average_mcs_cost.py').relative_to(ROOT))] = sha(EXT/'average_mcs_cost.py')
    checkpoint = Path(ENTRIES['XORSGAT']['checkpoint'])
    if sha(checkpoint) != ENTRIES['XORSGAT']['checkpoint_sha256']:
        raise ValueError('Wrong frozen checkpoint')
    protected = {str((folder(c)/name).relative_to(ROOT)): sha(folder(c)/name)
                 for c in historical for name in ('scenarios.csv','summary.json','manifest.json','completed.json')}
    protected[str(checkpoint.relative_to(ROOT))] = sha(checkpoint)
    for rel, digest in sources.items():
        target = JOB/'source_snapshot'/rel
        if target.exists():
            if sha(target) != digest: raise ValueError('Supplement source snapshot changed')
        else:
            target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes((ROOT/rel).read_bytes())
    write_json(JOB/'plan.json', dict(started_at=now(), cases=cases, seeds=SEEDS, steps=200,
        workers=workers, total_scenarios=500, checkpoint_episode=880, source_sha256=sources,
        historical_inputs_sha256=protected, original_batch_plan_unchanged=True,
        maximum_matching_wait_min=30, timeout_detection_min=35,
        no_training=True, error_policy='continue independent scenes/cells; retry failures'))
    errors = {}

    def progress():
        saved = sum(len(read_csv(folder(c)/'scenarios.csv')) for c in cases
                    if (folder(c)/'scenarios.csv').exists())
        write_json(JOB/'progress.json', dict(updated_at=now(), saved_scenarios=saved,
            total_scenarios=500, completed_cells=sum(completed(c) for c in cases), total_cells=5, errors=errors))

    progress(); pending = cases
    for attempt in (1, 2):
        failed = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(execute, c): c for c in pending}
            for future in as_completed(futures):
                c = futures[future]
                try:
                    future.result(); errors.pop(key(c), None)
                    print('WAIT30_COMPLETE '+key(c), flush=True)
                except Exception as exc:
                    errors[key(c)] = dict(error=repr(exc), traceback=traceback.format_exc(), attempt=attempt)
                    failed.append(c); print('WAIT30_FAILED_OTHERS_CONTINUE '+key(c), flush=True)
                progress()
        pending = failed
        if not pending: break
    intact = all(sha(ROOT/p) == digest for p, digest in {**sources, **protected}.items())
    done = all(completed(c) for c in cases); plots = False
    if done and intact:
        try: refresh_plots(); plots = True
        except Exception as exc: errors['plot'] = dict(error=repr(exc), traceback=traceback.format_exc())
    if not intact: errors['integrity'] = dict(error='Source/checkpoint/historical raw results changed')
    write_json(JOB/('completed.json' if done and intact and plots else 'incomplete.json'),
        dict(finished_at=now(), completed_cells=sum(completed(c) for c in cases), total_cells=5,
             scenes=500 if done else None, historical_data_unchanged=intact,
             waiting_plots_updated=plots, errors=errors))
    progress()
    print('WAIT30_SUPPLEMENT_COMPLETE' if done and intact and plots else 'WAIT30_SUPPLEMENT_INCOMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(1,2,4), default=4)
    try: coordinator(parser.parse_args().workers)
    except Exception as exc:
        JOB.mkdir(parents=True, exist_ok=True)
        write_json(JOB/'incomplete.json', dict(failed_at=now(), error=repr(exc), traceback=traceback.format_exc()))
        raise
