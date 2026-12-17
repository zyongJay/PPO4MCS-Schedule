"""Resumable per-scene collection; independent failures never discard other scenes."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
from protocol import (ROOT, CODE, OURS, MODELS, ENTRIES, SEEDS, METRIC_VERSION,
                      key, folder, now, sha, read_csv, write_csv, write_json,
                      legacy_references)
from loaders import load, install_environment

NON_METRICS = {'model', 'checkpoint_episode', 'num_ev', 'num_mcs', 'num_fcs',
    'ev_energy_mean_kwh', 'ev_energy_std_kwh', 'low_power_threshold_kwh',
    'maximum_matching_wait_min', 'scenario_seed', 'steps', 'initial_world_sha256',
    'exogenous_sha256', 'rollout_seconds'}


def metrics(world, movement):
    from metrics_v15_xorsgcn import episode_business_metrics
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import business_metrics
    values = {**episode_business_metrics(world), **business_metrics(world, movement)}
    matched = [e for e in world.EVs if e.is_charged]
    actual = [float(e._evaluation_actual_detour_km) for e in matched]
    legacy = [float(e._evaluation_legacy_detour_km) for e in matched]
    total = sum(actual)
    values.update(total_ev_detour_distance_km=total, detour_ev_count=len(matched),
        avg_ev_detour_distance_km=total/len(matched) if matched else math.nan,
        avg_ev_detour_per_initial_ev_km=total/len(world.EVs),
        legacy_ev_detour_total_km=sum(legacy),
        legacy_detour_negative_count=sum(v < -1e-8 for v in legacy),
        legacy_detour_negative_total_km=sum(v for v in legacy if v < -1e-8),
        avg_mcs_ev_charging_revenue=values['mcs_ev_charging_revenue']/len(world.MCSs),
        **world.initial_energy_statistics)
    for kind in ('MCS', 'FCS'):
        group = [e for e in matched if e.charge_provider_type == kind]
        values[kind.lower() + '_ev_detour_total_km'] = sum(e._evaluation_actual_detour_km for e in group)
        values[kind.lower() + '_ev_detour_count'] = len(group)
    return {k: float(v) if math.isfinite(float(v)) else None for k,v in values.items()}


def aggregate(rows, names):
    import numpy as np
    out = dict(scenarios=len(rows))
    for name in names:
        xs = [float(r[name]) for r in rows if r[name] not in ('', None)]
        out[name] = float(np.mean(xs)) if xs else None
        out[name + '_std_across_scenarios'] = float(np.std(xs)) if xs else None
        out[name + '_valid_scenarios'] = len(xs)
    return out


def collect(c, agent, Engine, episode, seed, steps, references, physical_rows):
    from experiments.baselines.common.environment import initial_world_hash
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, METRICS
    engine = Engine(seed, 200)
    state_hash = initial_world_hash(engine.world)
    if physical_rows is not None and state_hash != physical_rows[seed]['initial_world_sha256']:
        raise ValueError('Different initial physical world')
    movement, started = MovementCost(), time.perf_counter()
    for _ in range(steps):
        done = engine.execute(engine.prepare(agent)); movement.observe(engine.world)
        if done: break
    if engine.step != steps: raise ValueError('Early episode termination')
    values = metrics(engine.world, movement)
    if steps == 200:
        for reference in references:
            if seed not in reference: continue  # Archived partial attempts.
            if state_hash != reference[seed]['initial_world_sha256']:
                raise ValueError('Legacy reference world differs')
            for name in METRICS:
                expected = float(reference[seed][name])
                equal = not math.isfinite(expected) if values[name] is None else math.isclose(
                    values[name], expected, rel_tol=0, abs_tol=1e-8)
                if not equal: raise ValueError('Historical metric differs: ' + name)
    return dict(model=c['model'], checkpoint_episode=episode, num_ev=c['ev'],
        num_mcs=c['mcs'], num_fcs=5, ev_energy_mean_kwh=c['mean'], ev_energy_std_kwh=c['std'],
        low_power_threshold_kwh=c['low'], maximum_matching_wait_min=c['wait'],
        scenario_seed=seed, steps=engine.step, initial_world_sha256=state_hash,
        exogenous_sha256=engine.world.exogenous_sha256, **values,
        rollout_seconds=time.perf_counter()-started)


def prepare_output(c, episode, generation, runtime, hashes):
    out = folder(c)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'manifest.json'
    collector = {name: sha(CODE/name) for name in ('worker.py', 'loaders.py', 'detour.py')}
    archived = []
    if path.exists():
        previous = json.loads(path.read_text())
        if previous['case'] != c or previous['checkpoint_sha256'] != ENTRIES.get(c['model'], {}).get('checkpoint_sha256'):
            raise ValueError('Cannot resume a different model/configuration')
        if previous.get('metric_version') != METRIC_VERSION or previous.get('collector_sha256') != collector:
            # Old raw-distance records cannot reconstruct actual-position
            # geometry. Preserve them, then replay with legacy16 parity checks.
            archive = out / 'prior_metric_attempts' / now().replace(':', '').replace('+', '_')
            archive.mkdir(parents=True, exist_ok=False)
            for name in ('manifest.json', 'scenarios.csv', 'summary.json', 'summary.csv',
                         'completed.json', 'scene_errors.json', 'partial.json', 'progress.json'):
                p = out/name
                if p.exists(): p.rename(archive/name)
            if (archive/'scenarios.csv').exists(): archived.append(archive/'scenarios.csv')
    if not path.exists():
        write_json(path, dict(started_at=now(), case=c,
            checkpoint=ENTRIES.get(c['model'], {}).get('checkpoint'),
            checkpoint_sha256=ENTRIES.get(c['model'], {}).get('checkpoint_sha256'),
            checkpoint_episode=episode, seeds=SEEDS, max_steps=200,
            generation=generation, runtime=runtime, device='cpu', greedy=True,
            source_sha256=hashes, collector_sha256=collector, metric_version=METRIC_VERSION,
            detour_definition='at matching: d(actual EV position,charger)+d(charger,next waypoint)-d(actual EV position,next waypoint); mean over matched EVs, including reset matches',
            legacy_negative_detours='recorded separately; original matching/charging/pricing unchanged',
            FCS_MCS_profit_parts_saved_separately=True,
            undefined_metrics='null/blank; valid counts saved',
            legacy_references=[str(p) for p in legacy_references(c)],
            no_training=True, no_reward=True, no_critic_or_target=True))
    return out, archived


def load_rows(path, c, episode):
    if not path.exists(): return {}
    result = {}
    for row in read_csv(path):
        seed = int(row['scenario_seed'])
        if seed not in SEEDS or seed in result or int(row['steps']) != 200:
            raise ValueError('Invalid persisted scene sequence')
        if (row['model'], int(row['num_ev']), int(row['num_mcs']), row['checkpoint_episode']) != (
                c['model'], c['ev'], c['mcs'], '' if episode is None else str(episode)):
            raise ValueError('Wrong persisted scene metadata')
        result[seed] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-json', required=True)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--seed', type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args(); c = json.loads(args.case_json)
    if c['model'] not in MODELS: raise ValueError('Unknown model')
    agent, Engine, episode, generation = load(c)
    runtime = install_environment(c)
    from detour import install
    install()
    references = [{int(r['scenario_seed']):r for r in read_csv(p)} for p in legacy_references(c)]
    physical = OURS / f'result_5_{c["mcs"]}_{c["ev"]}/scenarios.csv'
    physical_rows = {int(r['scenario_seed']):r for r in read_csv(physical)} if physical.is_file() and (
        c['mean'], c['std'], c['low']) == (40, 16, 10) else None
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in sorted(CODE.glob('*.py'))}
    native = (c['ev'], c['mcs'], c['mean'], c['std'], c['wait'], c['low']) == (300,10,40,16,20,10)
    if args.check:
        steps = 200 if native or args.full else 8
        row = collect(c, agent, Engine, episode, args.seed, steps, references, physical_rows)
        (CODE/'preflights').mkdir(exist_ok=True)
        suffix = '' if args.seed == SEEDS[0] else '_seed' + str(args.seed)
        write_json(CODE/'preflights'/(c['model']+'_'+key(c)+suffix+'.json'), dict(
            passed=True, case=c, native_reference_checked=native, rows=[row],
            no_parameter_change=True, source_sha256=hashes, metric_version=METRIC_VERSION))
        print('CHECK_PASSED '+json.dumps(dict(seed=args.seed, legacy_negative_count=row['legacy_detour_negative_count'],
              avg_detour_km=row['avg_ev_detour_distance_km'])), flush=True)
        return
    out, archived = prepare_output(c, episode, generation, runtime, hashes)
    references.extend({int(r['scenario_seed']):r for r in read_csv(p)} for p in archived)
    rows = load_rows(out/'scenarios.csv', c, episode)
    history_path = out/'scene_errors.json'
    errors = json.loads(history_path.read_text()) if history_path.exists() else dict(active={}, history=[])
    for attempt in (1, 2):
        pending = [seed for seed in SEEDS if seed not in rows]
        if not pending: break
        for seed in pending:
            try:
                row = collect(c, agent, Engine, episode, seed, 200, references, physical_rows)
                write_csv(out/'scenarios.csv', [row], append=True)
                rows[seed] = row
                errors['active'].pop(str(seed), None)
                if len(rows) == 1 or len(rows)%10 == 0:
                    print(json.dumps(dict(model=c['model'], case=key(c), completed=len(rows), total=100)), flush=True)
            except Exception as exc:
                event = dict(seed=seed, attempt=attempt, failed_at=now(), error=repr(exc), traceback=traceback.format_exc())
                errors['active'][str(seed)] = event; errors['history'].append(event)
                print('SCENE_FAILED_CONTINUING '+json.dumps(event), flush=True)
            write_json(history_path, errors)
            write_json(out/'progress.json', dict(updated_at=now(), saved_scenarios=len(rows),
                failed_scenarios=len(errors['active']), total=100))
    if any(sha(ROOT/p) != digest for p,digest in hashes.items()):
        raise ValueError('Evaluation source changed during collection')
    if len(rows) != 100:
        write_json(out/'partial.json', dict(updated_at=now(), case=c, saved_scenarios=len(rows),
            missing_seeds=[s for s in SEEDS if s not in rows], errors=errors['active']))
        print('PARTIAL_CELL_OTHER_CELLS_MAY_CONTINUE', flush=True)
        sys.exit(3)
    ordered = [rows[s] for s in SEEDS]
    write_csv(out/'scenarios.csv', ordered)
    names = [k for k in ordered[0] if k not in NON_METRICS]
    summary = dict(case=c, **aggregate(ordered, names))
    write_json(out/'summary.json', summary)
    write_csv(out/'summary.csv', [{**c, **{k:v for k,v in summary.items() if k!='case'}}])
    write_json(out/'completed.json', dict(completed_at=now(), case=c, scenarios=100,
        checkpoint_episode=episode, metric_version=METRIC_VERSION, historical_metrics_equal=bool(references)))
    (out/'partial.json').unlink(missing_ok=True)
    print('COMPLETE '+str(out), flush=True)


if __name__ == '__main__': main()
