"""Evaluate historical multiplicative SGAT Best240 under the repaired fixed100 protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import traceback
from unittest.mock import patch
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE/'plan.json').read_text())
ROOT, OUT = Path(PLAN['root']), Path(PLAN['output'])
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('shared_sgat_fixed100', PLAN['evaluator_source'])
shared = importlib.util.module_from_spec(spec); sys.modules[spec.name] = shared; spec.loader.exec_module(shared)
shared.PLAN, shared.OUT = PLAN, OUT


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def prepare():
    m = shared.imports(); info = PLAN['policies']['sgat_old_best240']
    payload = m['torch'].load(info['checkpoint'], map_location='cpu', weights_only=False)
    meta = payload['metadata']; current = m['train'].source_hashes()
    assert meta['episode'] == 240 and meta['config'] == asdict(m['train'].Config())
    assert payload['model'] == m['runtime'].MODEL
    saved = json.loads(Path(info['config']).read_text())
    assert saved['aggregation'] == m['train'].AGGREGATION_CONFIG
    changed = {p:dict(historical=h, current=current.get(p)) for p, h in meta['source_sha256'].items() if current.get(p) != h}
    expected = {'demo/core.py', 'demo/environment.py', 'demo/world.py',
                'experiments/local_outcome_v1/lo_env.py', 'experiments/local_outcome_v1/test_local.py'}
    assert set(changed) == expected, changed
    assert set(current)-set(meta['source_sha256']) == {'demo/test_verify_world_reset.py'}
    corrected = json.loads(Path(PLAN['corrected_reference_manifest']).read_text())
    sources = dict(corrected['current_source_sha256'])
    assert all(shared.sha(ROOT/p) == h for p, h in sources.items())
    assert all(sources.get(p) == h for p, h in current.items())
    sources[str(Path(__file__).relative_to(ROOT))] = shared.sha(__file__)
    sources[str((HERE/'plan.json').relative_to(ROOT))] = shared.sha(HERE/'plan.json')
    assert shared.sha(saved['dataset']['path']) == saved['dataset']['sha256']
    assert (m['config'].NUM_EV, m['config'].NUM_MCS, m['config'].NUM_FCS) == (300, 10, 5)
    info['checkpoint_sha256'] = shared.sha(info['checkpoint'])
    manifest = dict(started_at=now(), protocol='historical_sgat_best240_repaired_environment_fixed100_v1',
                    policies=PLAN['policies'], seeds=PLAN['seeds'], horizon=200, counts=dict(ev=300, mcs=10, fcs=5),
                    device='cpu', greedy=True, workers=4, torch_threads_per_worker=1,
                    current_source_sha256=sources, historical_training_source_sha256=meta['source_sha256'],
                    environment_bridge=dict(changed=changed, added=['demo/test_verify_world_reset.py'],
                       model_routing_reward_ppo_matching_unchanged=True,
                       documented_patch=str(ROOT/'docs/sgat_product_env_fixed_retrain_20261105/environment_vs_original.patch')),
                    dataset=saved['dataset'], definitions=corrected['definitions'],
                    reference=dict(path=PLAN['reference'], policy=PLAN['reference_policy'], sha256=shared.sha(PLAN['reference'])),
                    environment=corrected['environment'], formal_critic_forward=False, optimizer_updates=False,
                    formal_learning_reward=False, evaluator_sha256=shared.sha(__file__),
                    shared_evaluator=str(PLAN['evaluator_source']), shared_evaluator_sha256=shared.sha(PLAN['evaluator_source']))
    shared.write_json(OUT/'manifest.json', manifest)
    for relative in sources:
        dest = OUT/'source_snapshot'/relative; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, dest)
    shutil.copy2(__file__, OUT/'evaluate.py'); shutil.copy2(HERE/'plan.json', OUT/'plan.json')


def initialize():
    shared.initialize_worker()


def scene(seed):
    return shared.evaluate_pair(seed)


def finish(results):
    import numpy as np
    rows = [results[seed][0] for seed in PLAN['seeds']]
    assert len(rows) == 100 and [r['seed'] for r in rows] == list(range(4100, 4200))
    summary = dict(policy='sgat_old_best240', checkpoint_episode=240, scenarios=100)
    for key, value in rows[0].items():
        if isinstance(value, (int, float)) and key not in ('seed', 'checkpoint_episode', 'steps', 'num_ev', 'num_mcs', 'num_fcs', 'rollout_seconds'):
            values = np.asarray([r[key] for r in rows], dtype=float)
            assert np.isfinite(values).all()
            summary[key] = float(values.mean()); summary[key+'_std_across_scenarios'] = float(values.std())
    shared.write_csv(OUT/'scenarios.csv', rows); shared.write_csv(OUT/'summary.csv', [summary])
    shared.write_json(OUT/'summary.json', summary)
    with (OUT/'matching_events.csv').open('w') as dest:
        for index, seed in enumerate(PLAN['seeds']):
            with (OUT/'scenes'/f'seed{seed}_matches.csv').open() as source:
                header = next(source)
                if index == 0:
                    dest.write(header)
                shutil.copyfileobj(source, dest)
    manifest = json.loads((OUT/'manifest.json').read_text())
    assert all(shared.sha(ROOT/p) == h for p, h in manifest['current_source_sha256'].items())
    assert all(shared.sha(info['checkpoint']) == info['checkpoint_sha256'] for info in manifest['policies'].values())
    assert shared.sha(manifest['dataset']['path']) == manifest['dataset']['sha256']
    assert shared.sha(PLAN['reference']) == manifest['reference']['sha256']
    shared.write_json(OUT/'completed.json', dict(completed_at=now(), scenarios=100, steps=200, checkpoint_episode=240,
         initial_states_match_fixed100_reference=True, deterministic_repeat_passed=True, source_dataset_weights_unchanged=True,
         primary_metrics=list(shared.PRIMARY), max_detour_difference_km=max(r['max_detour_difference_km'] for r in rows),
         files_sha256={n:shared.sha(OUT/n) for n in ('manifest.json', 'scenarios.csv', 'summary.csv', 'summary.json', 'matching_events.csv')}))
    print('COMPLETE '+str(OUT), flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--preflight', action='store_true'); args = parser.parse_args()
    if args.preflight:
        assert not (OUT/'manifest.json').exists()
        prepare(); initialize()
        first = scene(4100); repeated = shared.evaluate_pair(4100, repeat=True)
        assert [shared.stable_row(r) for r in first] == [shared.stable_row(r) for r in repeated]
        from experiments.candidate_supply_demand_v1.evaluation import evaluate as protocol
        policy = shared.POLICIES['sgat_old_best240'][0]
        with patch.multiple(protocol, runtime=shared.M['runtime'], train=shared.M['train'], inference=shared.M['inference']):
            parity = protocol.parity(policy, dict(path=Path(PLAN['policies']['sgat_old_best240']['checkpoint']), cfg=shared.M['train'].Config()))
        shared.write_json(OUT/'preflight.json', dict(passed=True, seed=4100, steps=200, deterministic_repeat=True,
             native_training_inference_parity=parity, repaired_environment_reference_matched=True,
             eight_metrics_present_and_finite=True, shared_evaluator_reused=True))
        print('PREFLIGHT_PASSED', flush=True); return
    assert json.loads((OUT/'preflight.json').read_text())['passed']
    assert not (OUT/'completed.json').exists()
    manifest = json.loads((OUT/'manifest.json').read_text())
    PLAN['policies'] = manifest['policies']
    assert manifest['evaluator_sha256'] == shared.sha(__file__)
    results = {}
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn'), initializer=initialize) as pool:
        futures = {pool.submit(scene, seed):seed for seed in PLAN['seeds']}
        for future in as_completed(futures):
            seed = futures[future]; results[seed] = future.result()
            shared.write_json(OUT/'progress.json', dict(updated_at=now(), scenes_completed=len(results), scenes_total=100))
    repeat = json.loads((OUT/'repeat/seed4100.json').read_text())
    assert [shared.stable_row(r) for r in results[4100]] == [shared.stable_row(r) for r in repeat]
    finish(results)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        shared.write_json(OUT/'failed.json', dict(failed_at=now(), traceback=traceback.format_exc()))
        raise
