"""Isolated seven-policy evaluation at EV700/MCS40/FCS5; no training."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent.parent
EXT = HERE.parent.parent
ROOT = EXT.parent
SHARED = EXT/'evaluation_v2'
sys.path.insert(0, str(SHARED))
from protocol import (MODELS as HISTORICAL_MODELS, SEEDS, ENTRIES, METRIC_VERSION,
                      case, now, sha, read_csv, write_json, source_hashes)

MODELS = tuple('Static' if m == 'Greedy-gap' else m for m in HISTORICAL_MODELS)
RUN = HERE/'_run'


def cases(): return [case(model=m, ev=700, mcs=40) for m in MODELS]


def output(c): return HERE/'models'/c['model']


def load_static(c):
    from loaders import load
    _, _, _, generation = load({**c, 'model': 'Greedy-gap'})
    from experiments.baselines.static.policy import StaticPolicy
    from experiments.baselines.common.environment import RuleEngine
    return StaticPolicy(), RuleEngine, None, generation


def worker_main(model, check):
    import worker
    c = next(c for c in cases() if c['model'] == model)
    worker.MODELS = MODELS
    worker.folder = output
    if model == 'Static':
        worker.load = load_static
        worker.legacy_references = lambda c: []
    if check:
        from detour import install
        agent, Engine, episode, generation = worker.load(c)
        runtime = worker.install_environment(c); install()
        references = [{int(r['scenario_seed']): r for r in read_csv(p)}
                      for p in worker.legacy_references(c)]
        row = worker.collect(c, agent, Engine, episode, SEEDS[0], 200, references, None)
        assert (row['num_ev'], row['num_mcs'], row['num_fcs'], row['steps']) == (700,40,5,200)
        if model != 'Static': assert episode == ENTRIES[model]['checkpoint_episode']
        (RUN/'preflights').mkdir(parents=True, exist_ok=True)
        write_json(RUN/'preflights'/(model+'.json'), dict(passed=True, case=c,
            tested_at=now(), runtime=runtime, generation=generation, rows=[row]))
        print('PREFLIGHT_PASSED '+model, flush=True)
    else:
        sys.argv = [str(SHARED/'worker.py'), '--case-json', json.dumps(c)]
        worker.main()


def completed(c):
    d = output(c)
    if not (d/'completed.json').is_file(): return False
    done = json.loads((d/'completed.json').read_text())
    manifest = json.loads((d/'manifest.json').read_text())
    return (done['case'] == c and done['scenarios'] == 100
            and done.get('metric_version') == METRIC_VERSION
            and manifest['checkpoint_sha256'] == ENTRIES.get(c['model'], {}).get('checkpoint_sha256')
            and [int(r['scenario_seed']) for r in read_csv(d/'scenarios.csv')] == SEEDS)


def execute(c, check=False):
    if not check and completed(c): return
    log = RUN/'logs'/((c['model']+'.preflight' if check else c['model'])+'.log')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--worker', c['model']]
    if check: command.append('--check')
    with log.open('a') as stream:
        stream.write('\nATTEMPT_STARTED '+now()+'\n'); stream.flush()
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    if not check and not completed(c): raise RuntimeError('Incomplete model result')


def coordinator(workers, preflight):
    RUN.mkdir(parents=True, exist_ok=True); (RUN/'logs').mkdir(exist_ok=True)
    lock = (RUN/'.run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources = source_hashes()
    for p in sorted((HERE/'code').glob('*.py')):
        sources[str(p.relative_to(ROOT))] = sha(p)
    protected = {str(p.relative_to(ROOT)): sha(p) for p in HERE.parent.iterdir() if p.is_file()}
    for name in MODELS:
        if name != 'Static':
            entry = ENTRIES[name]; p = Path(entry['checkpoint'])
            if sha(p) != entry['checkpoint_sha256']: raise ValueError('Checkpoint changed: '+name)
            protected[str(p.relative_to(ROOT))] = sha(p)
    all_cases = cases()
    if not preflight:
        for rel, digest in sources.items():
            target = RUN/'source_snapshot'/rel
            if target.exists():
                if sha(target) != digest: raise ValueError('Frozen source snapshot differs')
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT/rel).read_bytes())
        write_json(RUN/'plan.json', dict(started_at=now(), cases=all_cases, num_fcs=5,
            seeds=SEEDS, max_steps=200, total_scenarios=700, workers=workers, device='cpu',
            metric_version=METRIC_VERSION, source_sha256=sources, protected_inputs_sha256=protected,
            models=MODELS, no_training=True, greedy_inference=True,
            maximum_matching_wait_min=20, timeout_detection_min=25,
            energy_mean_kwh=40, energy_std_kwh=16, low_power_threshold_kwh=10,
            error_policy='continue independent scenes/models and retry failed work',
            original_comparison_directory_unchanged=True))
    errors = {}

    def progress():
        counts = {c['model']: len(read_csv(output(c)/'scenarios.csv'))
                  if (output(c)/'scenarios.csv').exists() else 0 for c in all_cases}
        write_json(RUN/('preflight_progress.json' if preflight else 'progress.json'), dict(
            updated_at=now(), saved_scenarios=sum(counts.values()), scenarios_by_model=counts,
            total_scenarios=700, completed_models=sum(completed(c) for c in all_cases),
            total_models=7, errors=errors))

    progress(); pending = all_cases
    for attempt in (1,2):
        failed = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(execute,c,preflight):c for c in pending}
            for future in as_completed(futures):
                c = futures[future]
                try:
                    future.result(); errors.pop(c['model'], None)
                    print(('PREFLIGHT_COMPLETE ' if preflight else 'MODEL_COMPLETE ')+c['model'], flush=True)
                except Exception as exc:
                    errors[c['model']] = dict(error=repr(exc), traceback=traceback.format_exc(), attempt=attempt)
                    failed.append(c); print('MODEL_FAILED_OTHERS_CONTINUE '+c['model'], flush=True)
                progress()
        pending = failed
        if not pending: break
    intact = all(sha(ROOT/p) == digest for p,digest in {**sources,**protected}.items())
    if preflight:
        reports = [json.loads((RUN/'preflights'/(m+'.json')).read_text()) for m in MODELS if m not in errors]
        identities = [(r['rows'][0]['initial_world_sha256'], r['rows'][0]['exogenous_sha256']) for r in reports]
        paired = len(set(identities)) == 1
        passed = intact and paired and not errors and len(reports) == 7
        write_json(RUN/'preflight_summary.json', dict(finished_at=now(), passed=passed,
            full_200_steps_per_model=True, paired_scenes=paired, sources_unchanged=intact, errors=errors))
        if not passed: raise RuntimeError('Preflight failed; see isolated logs')
        return
    done = all(completed(c) for c in all_cases); tables = False
    if intact and done:
        try:
            subprocess.run([sys.executable,'-B',str(HERE/'code/plot_results.py')],cwd=ROOT,check=True)
            tables = True
        except Exception as exc: errors['summary'] = dict(error=repr(exc),traceback=traceback.format_exc())
    if not intact: errors['integrity'] = dict(error='Frozen source/checkpoint/old comparison file changed')
    write_json(RUN/('completed.json' if done and intact and tables else 'incomplete.json'),
        dict(finished_at=now(), complete_models=sum(completed(c) for c in all_cases),
             total_models=7, total_scenarios=700, original_results_unchanged=intact,
             tables_and_figures_updated=tables, errors=errors))
    progress()
    print('COMPARISON_COMPLETE' if done and intact and tables else 'COMPARISON_INCOMPLETE_ITEMS_RECORDED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=MODELS)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--workers', type=int, choices=(1,2,4), default=4)
    args = parser.parse_args()
    if args.worker: worker_main(args.worker, args.check)
    else:
        try: coordinator(args.workers, args.preflight)
        except Exception as exc:
            RUN.mkdir(parents=True, exist_ok=True)
            write_json(RUN/('preflight_failed.json' if args.preflight else 'incomplete.json'),
                dict(failed_at=now(),error=repr(exc),traceback=traceback.format_exc()))
            raise
