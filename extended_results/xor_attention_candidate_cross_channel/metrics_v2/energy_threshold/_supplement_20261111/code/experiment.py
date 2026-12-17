"""Complete the old XORSGAT energy/threshold grid without replaying old cells."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
VIEW = RUN.parent
METRICS_ROOT = VIEW.parent
PROJECT = VIEW.parents[3]
LEGACY = PROJECT / 'legacy_environment'
SHARED = LEGACY / 'extended_results/evaluation_v2'
MEANS = (25, 30, 35, 40, 45, 50, 55, 60)
THRESHOLDS = (5, 10, 15, 20)
OLD_MEANS = (30, 35, 40, 45, 50)
sys.path.insert(0, str(LEGACY))
sys.path.insert(0, str(SHARED))
from protocol import case, key, SEEDS, ENTRIES, now, sha, read_csv, write_json, METRIC_VERSION


def all_cases():
    return [case(mean=m, low=t) for m in MEANS for t in THRESHOLDS]


def old_cases():
    return [c for c in all_cases() if c['mean'] in OLD_MEANS and c['low'] in (5, 10, 15)]


def cases():
    return [c for c in all_cases() if c not in old_cases()]


def output(c):
    return METRICS_ROOT / 'cells' / key(c)


def input_record():
    spec = importlib.util.spec_from_file_location('legacy_input_verifier', LEGACY / 'evaluate.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    result = verifier.verify_inputs()
    protected = {str(LEGACY / p): h for p, h in result['native_source_sha256'].items()}
    protected.update({str(LEGACY / p): h for p, h in result['evaluator_source_sha256'].items()})
    protected.update(result['datasets'])
    for p in (LEGACY / 'restoration_manifest.json', *sorted((RUN / 'code').glob('*.py'))):
        protected[str(p)] = sha(p)
    entry = ENTRIES['XORSGAT']
    protected[entry['checkpoint']] = entry['checkpoint_sha256']
    protected[entry['source_config']] = sha(entry['source_config'])
    for c in old_cases():
        if not completed(c):
            raise ValueError('Missing historical cell: ' + key(c))
        for name in ('manifest.json', 'summary.json', 'scenarios.csv', 'completed.json'):
            p = output(c) / name; protected[str(p)] = sha(p)
    return dict(protected_sha256=protected, native_verification=result)


def intact(record):
    return all(sha(p) == h for p, h in record['protected_sha256'].items())


def completed(c):
    d = output(c)
    if not (d / 'completed.json').exists():
        return False
    done = json.loads((d / 'completed.json').read_text())
    manifest = json.loads((d / 'manifest.json').read_text())
    return (done['case'] == c and done['scenarios'] == 100
        and done['metric_version'] == METRIC_VERSION
        and manifest['checkpoint_sha256'] == ENTRIES['XORSGAT']['checkpoint_sha256']
        and manifest['device'] == 'cpu'
        and [int(r['scenario_seed']) for r in read_csv(d / 'scenarios.csv')] == SEEDS)


def actor_hash(agent):
    digest = hashlib.sha256()
    for name, tensor in sorted(agent.actor.state_dict().items()):
        digest.update(name.encode()); digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def source_imports():
    result = {}
    for name, module in sorted(sys.modules.items()):
        value = getattr(module, '__file__', None)
        if not value:
            continue
        p = Path(value).resolve()
        if p.is_relative_to(LEGACY):
            result[name] = str(p.relative_to(LEGACY))
        elif p.is_relative_to(PROJECT) and p.relative_to(PROJECT).parts[0] in ('demo', 'experiments'):
            raise ValueError('Current fixed simulator imported: ' + str(p))
    for name in ('world', 'core', 'config', 'matching', 'lo_env'):
        if name not in result:
            raise ValueError('Missing restored module: ' + name)
    return result


def setup(c):
    import worker
    original_collect, original_metrics = worker.collect, worker.metrics
    reference = {int(r['scenario_seed']): r for r in read_csv(output(case()) / 'scenarios.csv')}

    def metrics(world, movement):
        values = original_metrics(world, movement)
        values['avg_mcs_movement_cost'] = values['mcs_cost'] / len(world.MCSs)
        count = values['detour_ev_count']
        values['legacy_avg_ev_detour_distance_km'] = values['legacy_ev_detour_total_km'] / count if count else None
        return values

    def collect(*args, **kwargs):
        row = original_collect(*args, **kwargs)
        if row['exogenous_sha256'] != reference[row['scenario_seed']]['exogenous_sha256']:
            raise ValueError('Trajectories or placements changed across grid interventions')
        return row

    worker.metrics = metrics; worker.collect = collect
    worker.folder = output
    worker.legacy_references = lambda c: []
    return worker


def check(c, contract=False):
    worker = setup(c)
    from detour import install
    agent, engine, episode, generation = worker.load(c)
    runtime = worker.install_environment(c); install()
    import core
    assert core.EV_LOW_POWER_THRESHOLD == c['low']
    sources = source_imports()
    before = actor_hash(agent)
    row = worker.collect(c, agent, engine, episode, 4100, 200, [], None)
    assert actor_hash(agent) == before
    fields = []
    if contract:
        expected = next(r for r in read_csv(output(c) / 'scenarios.csv') if int(r['scenario_seed']) == 4100)
        assert row['initial_world_sha256'] == expected['initial_world_sha256']
        for name, value in expected.items():
            if name not in row or name == 'rollout_seconds' or value == '' or row[name] is None:
                continue
            try:
                number = float(value)
            except ValueError:
                continue
            assert math.isclose(float(row[name]), number, rel_tol=0, abs_tol=1e-8), name
            fields.append(name)
    path = RUN / ('old_environment_contract.json' if contract else 'preflights/' + key(c) + '.json')
    write_json(path, dict(passed=True, tested_at=now(), case=c, steps=200, row=row,
        native_imports=sources, old_fields_checked=fields, actor_unchanged=True,
        runtime=runtime, generation=generation))
    print('CONTRACT_PASSED' if contract else 'PREFLIGHT_PASSED ' + key(c), flush=True)


def worker_main(c):
    record = json.loads((RUN / 'plan.json').read_text())['inputs']
    if not intact(record):
        raise ValueError('Protected inputs changed before cell')
    if c not in cases():
        raise ValueError('Refusing to replay a historical cell')
    worker = setup(c)
    original_prepare, original_load = worker.prepare_output, worker.load
    actors = []

    def load(config):
        result = original_load(config); actors.append((result[0], actor_hash(result[0])))
        return result

    def prepare(config, episode, generation, runtime, hashes):
        path = output(config) / 'manifest.json'
        if path.exists():
            saved = json.loads(path.read_text())
            if saved.get('supplement_frontend_sha256') != sha(__file__) or saved.get('protected_inputs') != record:
                raise ValueError('Cannot resume a different frontend or input set')
        out, archived = original_prepare(config, episode, generation, runtime, hashes)
        data = json.loads(path.read_text())
        data.update(environment='legacy_before_reset_fix', supplement_frontend_sha256=sha(__file__),
                    protected_inputs=record)
        write_json(path, data)
        return out, archived

    worker.load = load; worker.prepare_output = prepare
    sys.argv = [str(SHARED / 'worker.py'), '--case-json', json.dumps(c)]
    worker.main()
    assert all(actor_hash(agent) == digest for agent, digest in actors)
    assert intact(record)
    write_json(output(c) / 'restored_imports.json', source_imports())


def execute(c, check_only=False):
    if not check_only and completed(c):
        return
    cmd = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--mean', str(c['mean']),
           '--threshold', str(c['low']), '--check' if check_only else '--worker']
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    log = RUN / 'logs' / (key(c) + ('.preflight.log' if check_only else '.log'))
    with log.open('a') as stream:
        subprocess.run(cmd, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if not check_only and not completed(c):
        raise RuntimeError('Incomplete cell')


def coordinator():
    for name in ('logs', 'preflights'):
        (RUN / name).mkdir(exist_ok=True)
    lock = (RUN / '.run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record = input_record()
    if (RUN / 'plan.json').exists():
        assert json.loads((RUN / 'plan.json').read_text())['inputs'] == record
    else:
        write_json(RUN / 'plan.json', dict(created_at=now(), inputs=record, means=MEANS,
            thresholds=THRESHOLDS, existing_cases=old_cases(), new_cases=cases(), seeds=SEEDS,
            max_steps=200, num_ev=300, num_mcs=10, num_fcs=5, std=16, wait=20,
            device='cpu', workers=4, environment='legacy_before_reset_fix',
            new_scenarios=1700, reused_scenarios=1500, no_training=True, automatic_monitor=False))
    for path, digest in record['protected_sha256'].items():
        p = Path(path)
        if p.suffix == '.py' and p.is_relative_to(PROJECT):
            target = RUN / 'source_snapshot' / p.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert sha(target) == digest
            else:
                target.write_bytes(p.read_bytes())
    errors = {}

    def progress(phase):
        counts = {key(c): len(read_csv(output(c) / 'scenarios.csv')) if (output(c) / 'scenarios.csv').exists() else 0
                  for c in cases()}
        write_json(RUN / 'progress.json', dict(updated_at=now(), phase=phase, total_new_cells=17,
            completed_new_cells=sum(completed(c) for c in cases()), saved_scenarios=sum(counts.values()),
            total_new_scenarios=1700, preflight_cells=len(list((RUN / 'preflights').glob('*.json'))),
            scenes_by_cell=counts, errors=errors))

    progress('old_environment_contract')
    subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--contract'], cwd=PROJECT, check=True)
    progress('preflight')
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(execute, c, True): c for c in cases()}
        for future in as_completed(futures):
            c = futures[future]
            try:
                future.result()
            except Exception as exc:
                errors[key(c)] = repr(exc)
            progress('preflight')
    if errors or not intact(record):
        raise RuntimeError('Preflight failed; inspect per-cell logs')
    write_json(RUN / 'preflight_summary.json', dict(passed=True, completed_at=now(), cells=17,
                full200_steps=True, exogenous_states_match_old_grid=True))
    progress('testing')
    pending = cases()
    for attempt in (1, 2):
        failed = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(execute, c): c for c in pending}
            for future in as_completed(futures):
                c = futures[future]
                try:
                    future.result(); errors.pop(key(c), None)
                except Exception as exc:
                    errors[key(c)] = dict(error=repr(exc), attempt=attempt); failed.append(c)
                progress('testing')
        pending = failed
        if not pending:
            break
    if not all(completed(c) for c in cases()) or not intact(record):
        raise RuntimeError('Incomplete supplement; successful scene rows retained')
    subprocess.run([sys.executable, '-B', str(RUN / 'code/plot_results.py')], cwd=PROJECT, check=True)
    write_json(RUN / 'completed.json', dict(completed_at=now(), new_cells=17, new_scenarios=1700,
        combined_cells=32, combined_scenarios=3200, protected_inputs_unchanged=True,
        old_results_reused_without_replay=True, all8_metrics=True, both_detour_definitions=True))
    progress('completed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mean', type=int, choices=MEANS)
    parser.add_argument('--threshold', type=int, choices=THRESHOLDS)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--contract', action='store_true')
    args = parser.parse_args()
    if args.contract:
        check(case(), True)
    elif args.worker or args.check:
        if args.mean is None or args.threshold is None:
            parser.error('Worker/check requires --mean and --threshold')
        config = case(mean=args.mean, low=args.threshold)
        if args.check:
            check(config)
        else:
            worker_main(config)
    else:
        try:
            coordinator()
        except Exception as exc:
            write_json(RUN / 'incomplete.json', dict(failed_at=now(), error=repr(exc), traceback=traceback.format_exc()))
            raise
