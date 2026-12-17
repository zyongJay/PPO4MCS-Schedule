"""Frozen Best880 probe in the current, constructor-initialized OURS environment.

This is a distinct protocol from the historical reset-based evaluations.
Only new probe outputs are written; no model, simulator or old result is edited.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/reset-fixed-checkpoint-probe-mpl')
TOLERANCE = 1e-8
SEEDS = (4100, 4101, 4102, 4103, 4104)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def actor_hash(actor):
    digest = hashlib.sha256()
    for name, value in actor.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'results')
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(42)
    from experiments.candidate_cross_channel_v1 import inference, runtime, train
    from core import EV, euclidean_distance
    from world import World
    from experiments.baselines.common.environment import initial_world_hash
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics
    import config

    assert (config.NUM_EV, config.NUM_MCS, config.NUM_FCS) == (300, 10, 5)
    registry_path = ROOT / 'extended_results/compared_models_checkpoints/manifest.json'
    entry = next(e for e in json.loads(registry_path.read_text())['checkpoints']
                 if e['display_name'] == 'XORSGAT')
    checkpoint = Path(entry['checkpoint'])
    if sha(checkpoint) != entry['checkpoint_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    saved_config = json.loads(Path(entry['source_config']).read_text())
    current_sources = {rel: sha(ROOT / rel) for rel in saved_config['source_sha256']}
    differences = {rel: dict(trained=digest, current=current_sources[rel])
                   for rel, digest in saved_config['source_sha256'].items()
                   if digest != current_sources[rel]}
    allowed_changes = {'demo/world.py', 'demo/environment.py',
                       'experiments/local_outcome_v1/lo_env.py',
                       'experiments/local_outcome_v1/test_local.py'}
    if set(differences) != allowed_changes:
        raise ValueError('Unexpected changes outside the documented reset fix')
    policy, metadata = inference.InferenceAgent.load(checkpoint, 'cpu')
    assert metadata['episode'] == entry['checkpoint_episode'] == 880
    assert sum(p.numel() for p in policy.actor.parameters()) == 65221
    assert not policy.actor.training and not any(p.requires_grad for p in policy.actor.parameters())
    actor_before = actor_hash(policy.actor)
    Engine = train.base.collect.__globals__['Engine']
    assert Engine.__init__.__globals__['World'] is World
    os.chdir(ROOT / 'demo')
    dataset = Path(config.TRACK_DATA_PATH).resolve()
    dataset_before = sha(dataset)
    geometry_path = ROOT / 'extended_results/evaluation_v2/detour.py'
    spec = importlib.util.spec_from_file_location('probe_geometry', geometry_path)
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)

    class FrozenActorAdapter:
        def decide(self, observations, state, context, uniforms, *, greedy=False):
            if not greedy:
                raise ValueError('This probe requires deterministic greedy inference')
            choices = policy.choose_with_context(observations, context)
            # The physical engine does not consume PPO log-probabilities/values.
            return choices, [0.] * len(choices), [0.] * len(choices)

    manifest = dict(started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        protocol='post_reset_fix_constructor_scene_v1', checkpoint=str(checkpoint),
        checkpoint_sha256=entry['checkpoint_sha256'], checkpoint_episode=880,
        model=runtime.MODEL, actor_parameters=65221, device='cpu', greedy=True,
        seeds=list(SEEDS), repeated_seed=4100, steps=200, counts=dict(ev=300, mcs=10, fcs=5),
        construction_energy=dict(mean=config.EV_POWER_MEAN, std=config.EV_POWER_STD,
                                 selection='retain EV if sampled energy < trajectory distance * POWER_UNIT'),
        scene_initialization='current OURS Engine: new World, no second reset or energy draw',
        actual_initial_energy='constructor samples after trajectory-selection filtering; realized statistics saved',
        maximum_matching_wait_min=config.MAX_WAIT_TIME_STEPS * config.STEP_DURATION_MIN,
        matching_formula='unchanged: d(actual,charger)+d(charger,next)-d(track[index],next)',
        actual_position_formula='d(actual,charger)+d(charger,next)-d(actual,next)',
        equality_absolute_tolerance_km=TOLERANCE, actor_context_fields=5,
        normalization='unchanged trained raw/readout reference scales',
        training_updates=False, critic_loaded_or_executed=False,
        reward_accounting='existing physical training Engine ledger executes; no losses or optimizer updates',
        trained_vs_current_source_differences=differences,
        current_trained_sources_sha256=current_sources, evaluator_sha256=sha(__file__),
        dataset=str(dataset), dataset_sha256=dataset_before,
        geometry_source_sha256=sha(geometry_path), old_results_overwritten=False)
    write_json(output / 'manifest.json', manifest)

    current = {}
    all_events, rows, fingerprints = [], [], {}
    original_set_target = EV.set_target

    def capture(ev, obj, provider_id, provider_type, charge_pos, charge_power_kwh,
                charge_time_min, detour_dist_km):
        p = list(ev.pos)
        t = list(ev.track[ev.track_index])
        u = list(ev.track[min(ev.track_index + 1, len(ev.track) - 1)])
        legacy = float(detour_dist_km)
        actual = geometry.geometric_detour_km(p, charge_pos, u, euclidean_distance)
        recomputed = (euclidean_distance(*p, *charge_pos)
                      + euclidean_distance(*charge_pos, *u)
                      - euclidean_distance(*t, *u)) / 1000.
        assert math.isclose(legacy, recomputed, rel_tol=0, abs_tol=TOLERANCE)
        result = original_set_target(ev, obj, provider_id, provider_type, charge_pos,
                                     charge_power_kwh, charge_time_min, detour_dist_km)
        current['events'].append(dict(run_id=current['run_id'], seed=current['seed'],
            step=current['step'], ev_id=ev.id, provider_type=provider_type, provider_id=provider_id,
            track_index=ev.track_index, actual_lon=p[0], actual_lat=p[1],
            track_lon=t[0], track_lat=t[1], next_lon=u[0], next_lat=u[1],
            charger_lon=charge_pos[0], charger_lat=charge_pos[1],
            position_track_gap_km=euclidean_distance(*p, *t) / 1000.,
            legacy_detour_km=legacy, actual_position_detour_km=actual,
            signed_difference_km=legacy - actual, absolute_difference_km=abs(legacy - actual),
            booked_charge_kwh=float(charge_power_kwh)))
        return result

    with patch.object(EV, 'set_target', capture), patch.object(World, 'reset_world',
            side_effect=AssertionError('Current OURS probe must not call reset_world')):
        for index, seed in enumerate((*SEEDS, 4100)):
            run_id = f'seed{seed}_run{2 if index == len(SEEDS) else 1}'
            current.clear()
            current.update(run_id=run_id, seed=seed, step=0, events=[])
            started = time.perf_counter()
            engine = Engine(seed, 200, train.Config().reward)
            initial_hash = initial_world_hash(engine.world)
            initial_mismatched = sum(list(e.pos) != list(e.track[e.track_index]) for e in engine.world.EVs)
            initial_energy = [float(e.remain) for e in engine.world.EVs]
            maximum_unmatched_gap = 0.
            movement = MovementCost()
            action_digest = hashlib.sha256()
            for _ in range(200):
                for e in engine.world.EVs:
                    if not e.is_charged:
                        maximum_unmatched_gap = max(maximum_unmatched_gap,
                            euclidean_distance(*e.pos, *e.track[e.track_index]) / 1000.)
                prepared = engine.prepare(FrozenActorAdapter(), greedy=True)
                action_digest.update(json_bytes(prepared.actions))
                current['step'] = engine.step + 1
                done = engine.execute(prepared)
                movement.observe(engine.world)
                if done:
                    break
            assert engine.step == 200
            events = current['events']
            matched = [e for e in engine.world.EVs if e.is_charged]
            assert len(events) == len(matched) == len({e['ev_id'] for e in events})
            old_mean = statistics.fmean(e['legacy_detour_km'] for e in events)
            new_mean = statistics.fmean(e['actual_position_detour_km'] for e in events)
            final = {k: float(v) if math.isfinite(float(v)) else None
                     for k, v in business_metrics(engine.world, movement).items()}
            core = dict(steps=engine.step, initial_world_sha256=initial_hash, action_trace_sha256=action_digest.hexdigest(),
                **final, matched_EV_count=len(events),
                legacy_avg_ev_detour_km=old_mean, actual_position_avg_ev_detour_km=new_mean,
                mean_absolute_event_difference_km=statistics.fmean(e['absolute_difference_km'] for e in events),
                max_absolute_event_difference_km=max(e['absolute_difference_km'] for e in events),
                differing_match_count=sum(e['absolute_difference_km'] > TOLERANCE for e in events),
                legacy_negative_count=sum(e['legacy_detour_km'] < -TOLERANCE for e in events),
                initial_position_track_mismatch_count=initial_mismatched,
                max_unmatched_position_track_gap_km=maximum_unmatched_gap,
                max_matching_position_track_gap_km=max(e['position_track_gap_km'] for e in events),
                initial_matching_count=sum(e['step'] == 0 for e in events),
                initial_energy_mean_kwh=statistics.fmean(initial_energy),
                initial_energy_std_kwh=statistics.pstdev(initial_energy))
            trace = [{k: v for k, v in e.items() if k not in ('run_id', 'seed')} for e in events]
            fingerprint = hashlib.sha256(json_bytes(dict(summary=core, matching_events=trace))).hexdigest()
            if seed in fingerprints:
                assert fingerprints[seed] == fingerprint, 'Repeated seed was not deterministic'
            fingerprints[seed] = fingerprint
            row = dict(run_id=run_id, seed=seed, deterministic_repeat=index == len(SEEDS),
                       **core, rollout_seconds=time.perf_counter() - started)
            rows.append(row)
            all_events.extend(events)
            write_csv(output / 'scenarios.csv', rows)
            write_csv(output / 'matching_events.csv', all_events)
            print(json.dumps({k: row[k] for k in ('run_id', 'steps', 'matched_EV_count',
                'legacy_avg_ev_detour_km', 'actual_position_avg_ev_detour_km',
                'max_absolute_event_difference_km', 'differing_match_count', 'rollout_seconds')}), flush=True)

    assert sha(checkpoint) == entry['checkpoint_sha256']
    assert actor_hash(policy.actor) == actor_before
    assert sha(dataset) == dataset_before
    assert all(sha(ROOT / rel) == value for rel, value in current_sources.items())
    unique = [r for r in rows if not r['deterministic_repeat']]
    summary = dict(unique_scenarios=len(unique), total_runs=len(rows), steps_per_scene=200,
        matched_EV_count_unique_seeds=sum(r['matched_EV_count'] for r in unique),
        legacy_scene_equal_mean_km=statistics.fmean(r['legacy_avg_ev_detour_km'] for r in unique),
        actual_position_scene_equal_mean_km=statistics.fmean(r['actual_position_avg_ev_detour_km'] for r in unique),
        max_absolute_event_difference_km=max(r['max_absolute_event_difference_km'] for r in rows),
        differing_matches_unique_seeds=sum(r['differing_match_count'] for r in unique),
        initial_position_track_mismatches=sum(r['initial_position_track_mismatch_count'] for r in rows),
        max_unmatched_position_track_gap_km=max(r['max_unmatched_position_track_gap_km'] for r in rows),
        legacy_negative_count_unique_seeds=sum(r['legacy_negative_count'] for r in unique),
        all_matches_equal_within_tolerance=all(r['differing_match_count'] == 0 for r in rows),
        deterministic_repeat_seed4100_passed=True, actor_unchanged=True, checkpoint_unchanged=True,
        sources_and_dataset_unchanged=True, old_results_overwritten=False)
    write_json(output / 'summary.json', summary)
    write_json(output / 'completed.json', dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        **summary, files_sha256={name: sha(output / name) for name in
            ('manifest.json', 'scenarios.csv', 'matching_events.csv', 'summary.json')}))
    print('COMPLETE ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
