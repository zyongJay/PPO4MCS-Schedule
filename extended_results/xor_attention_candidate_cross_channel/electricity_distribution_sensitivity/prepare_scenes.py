"""Freeze paired initial scenes and prove native Best880 parity before the grid."""
import json
import math
import sys

sys.dont_write_bytecode = True
from settings import (CODE, SEEDS, HORIZON, REFERENCE, CHECKPOINT_SHA256,
                      now, verify_sources, read_csv, write_json, load_policy)


def main():
    scale, (policy, inference, features, saved, generation) = load_policy()
    from world_adapter import install
    install(40, 16)
    path = CODE / 'paired_scenes.json'
    if path.exists():
        raise FileExistsError('Paired scenes already prepared')
    scenes = []
    for seed in SEEDS:
        engine = inference.InferenceEngine(seed, HORIZON)
        scenes.append(dict(scenario_seed=seed, **engine.world.electricity_initial_snapshot))
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import METRICS
    row, identity, graph = scale.rollout(policy, inference, features, 10, 300,
                                         SEEDS[0], check_graph=True)
    reference = read_csv(REFERENCE / 'scenarios.csv')[0]
    if row['initial_world_sha256'] != reference['initial_world_sha256']:
        raise ValueError('Baseline adapter changed native physical state')
    for key in METRICS:
        if not math.isclose(float(row[key]), float(reference[key]), rel_tol=0, abs_tol=1e-8):
            raise ValueError('Native Best880 baseline parity failed: ' + key)
    verify_sources()
    write_json(path, scenes)
    write_json(CODE / 'preflight.json', dict(passed=True, checked_at=now(),
        checkpoint_sha256=CHECKPOINT_SHA256, paired_scenes=len(scenes),
        full_native_baseline_parity=True, scenario_seed=SEEDS[0], steps=HORIZON,
        graph_audit=graph, metrics=row, original_scene_generation_preserved=True))
    print('PAIRED100_SCENES_READY; NATIVE_BEST880_PARITY_PASSED', flush=True)


if __name__ == '__main__':
    main()
