"""Actor-only cross-size worker. Each size MUST run in a fresh process."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
from protocol import (ROOT, HERE, CHECKPOINT, REFERENCE, SEEDS, TRAIN_COUNTS,
                      HORIZON, directory, now, sha, verify_sources, read_csv,
                      write_csv, write_json, summarize)


def load_policy(evs):
    """Set process-local layout before importing any simulator/graph module.

    Size metadata/layout changes, learned feature semantics and parameters do
    not. Four node counts and two readout counts retain TRAINING denominators.
    Nothing is assigned to a file or another process's module namespace.
    """
    if any(name in sys.modules for name in ('config', 'world', 'node_features_v15')):
        raise RuntimeError('Cross-size worker requires a fresh interpreter')
    saved_config, historical = verify_sources()
    sys.path.insert(0, str(ROOT / 'demo'))
    sys.path.insert(0, str(ROOT))
    import config
    config.NUM_EV, config.NUM_MCS, config.NUM_FCS = evs, 10, 5
    import torch
    import numpy as np
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(42)
    payload = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    if (payload['model'] != 'xor_attention_candidate_supply_demand'
            or payload['version'] != 'candidate_supply_demand_v1_withprior_ppo_only'
            or payload['metadata']['episode'] != 800
            or payload['raw_features']['node_counts'] != TRAIN_COUNTS):
        raise ValueError('Wrong model/episode/training scale')
    cfg = payload['metadata']['config']
    if (cfg['success_coef'] != 0 or cfg['edge_coef'] != 0
            or cfg['auxiliary_objective'] != 'none' or cfg['raw_feature_mask'] != 'none'
            or cfg['readout_version'] != 'candidate_supply_demand_v1'):
        raise ValueError('Wrong policy contract')
    import node_features_v15 as features
    features.OPTIMIZED_SCHEMA['neighbor_count_maxima'] = deepcopy(
        payload['raw_features']['neighbor_count_maxima'])
    expected = deepcopy(payload['raw_features'])
    expected['node_counts'] = dict(mcs=10, fcs=5, ev=evs)
    if features.OPTIMIZED_SCHEMA != expected:
        raise ValueError('Feature schema changed beyond node counts')
    from experiments.candidate_supply_demand_v1 import model, inference
    original_geometry = model.geometry

    def frozen_count_geometry(encoded, candidates):
        geo = original_geometry(encoded, candidates)
        frozen = torch.stack((
            geo['demand_mask'].sum(-1).to(candidates.dtype).log1p() / math.log1p(300),
            geo['supply_mask'].sum(-1).to(candidates.dtype).log1p() / math.log1p(14)), -1)
        if evs == 300 and not torch.equal(geo['counts'], frozen):
            raise ValueError('Reference-size normalization changed')
        geo['counts'] = frozen
        return geo

    model.geometry = frozen_count_geometry
    actor = model.Actor()
    actor.load_state_dict(payload['actor'], strict=True)
    if any(not torch.equal(value, payload['actor'][key]) for key, value in actor.state_dict().items()):
        raise ValueError('Actor weights changed')
    if sum(p.numel() for p in actor.parameters()) != 48645:
        raise ValueError('Actor parameter count changed')
    actor.requires_grad_(False)
    actor.eval()
    inference.require_enabled_counts()
    policy = inference.InferenceAgent(actor, 'cpu')
    return policy, inference, features, saved_config, historical


def exogenous_identity(world):
    """Compare initial placement/tracks, excluding load-dependent reset matches."""
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    result = dict(mcs_positions_sha256=digest([(m.id, m.pos) for m in world.MCSs]),
                  fcs_positions_sha256=digest([(f.id, f.pos) for f in world.FCSs]))
    for count in (100, 200, 300, 400, 500):
        if count <= len(world.EVs):
            result[f'ev_prefix_{count}_sha256'] = digest([
                (e.id, e.pos, e.remain, e.need_power, e.track, e.track_index)
                for e in world.EVs[:count]])
    return result


def audit_graph(engine, policy, features, evs):
    """Assert all requested nodes are present and neural graph routes decode."""
    import numpy as np
    import torch
    from experiments.candidate_supply_demand_v1 import model
    world = engine.world
    if (len(world.FCSs), len(world.MCSs), len(world.EVs)) != (5, 10, evs):
        raise ValueError('Wrong physical environment size')
    graph, mcs_index, ev_index = world.obs_builder.graph_builder.build()
    if len(mcs_index) != 10 or len(ev_index) != evs:
        raise ValueError('Truncated graph node mapping')
    states = torch.as_tensor(np.r_[np.float32(0), graph][None])
    encoder = policy.actor.graph_encoder
    _, mcs, fcs, ev, packed = encoder.unpack(states)
    if (mcs.shape[1:], fcs.shape[1:], ev.shape[1:]) != ((10, 18), (5, 10), (evs, 13)):
        raise ValueError('Wrong raw node tensor shapes')
    edges = encoder.decode_edges(packed)
    with torch.inference_mode():
        encoded = encoder.stages(states)
        if encoded.second_b.shape != (1, 15 + evs, 32):
            raise ValueError('Missing graph nodes in persistent XOR channels')
        candidates = torch.zeros((1, 1, 10))
        candidates[..., 6] = -1
        candidates[..., 7] = 1
        geo = model.geometry(encoded, candidates)
        expected = torch.stack((geo['demand_mask'].sum(-1).float().log1p() / math.log1p(300),
                                geo['supply_mask'].sum(-1).float().log1p() / math.log1p(14)), -1)
        torch.testing.assert_close(geo['counts'], expected, rtol=0, atol=0)
    return dict(physical_counts=dict(fcs=5, mcs=10, ev=evs),
                raw_node_widths=dict(mcs=18, fcs=10, ev=13),
                policy_state_width=len(graph)+1, graph_nodes=15+evs,
                directed_edge_counts={name: len(edge[0]) for name, edge in edges.items()},
                node_count_denominators=features.OPTIMIZED_SCHEMA['neighbor_count_maxima'],
                readout_count_denominators=[300, 14], actor_parameters=48645,
                strict_weight_loading=True, all_nodes_present=True)


def rollout(policy, inference, evs, seed, steps=HORIZON, audit=False):
    from experiments.baselines.common.environment import initial_world_hash
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics
    engine = inference.InferenceEngine(seed, HORIZON)
    world_hash = initial_world_hash(engine.world)
    identity = exogenous_identity(engine.world)
    audit_data = None
    if audit:
        import node_features_v15 as features
        audit_data = audit_graph(engine, policy, features, evs)
    movement = MovementCost()
    started = time.perf_counter()
    for _ in range(steps):
        done = engine.execute(engine.prepare(policy))
        movement.observe(engine.world)
        if done:
            break
    if engine.step != steps:
        raise ValueError('Unexpected early termination')
    row = dict(policy='candidate_supply_demand_v1', checkpoint_kind='best',
               checkpoint_episode=800, num_fcs=5, num_mcs=10, num_ev=evs,
               scenario_seed=seed, steps=engine.step, initial_world_sha256=world_hash,
               **business_metrics(engine.world, movement),
               rollout_seconds=time.perf_counter()-started)
    return row, identity, audit_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evs', type=int, choices=(100, 200, 300, 400, 500), required=True)
    parser.add_argument('--check', action='store_true', help='300: historical full-scene parity; others:8steps')
    args = parser.parse_args()
    policy, inference, features, saved, historical = load_policy(args.evs)
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import METRICS, DEFINITIONS
    if args.check:
        row, identity, audit = rollout(policy, inference, args.evs, SEEDS[0],
                                       HORIZON if args.evs == 300 else 8, audit=True)
        if args.evs == 300:
            ref = read_csv(REFERENCE / 'scenarios.csv')[0]
            if row['initial_world_sha256'] != ref['initial_world_sha256']:
                raise ValueError('Historical physical scene mismatch')
            for name in METRICS:
                if not math.isclose(float(row[name]), float(ref[name]), rel_tol=0, abs_tol=1e-8):
                    raise ValueError('Historical inference metric mismatch: ' + name)
        output = HERE / 'validation'
        output.mkdir(exist_ok=True)
        write_json(output / f'ev_{args.evs}.json', dict(
            passed=True, checked_at=now(), seed=4100, steps=row['steps'],
            historical_metrics_equal=args.evs == 300, audit=audit,
            exogenous_identity=identity, metrics=row))
        print('CHECK_PASSED ' + str(args.evs), flush=True)
        return
    if args.evs == 300:
        raise ValueError('Reuse historical300-EV results, do not rerun')
    output = directory(args.evs)
    output.mkdir(exist_ok=False)
    source_files = {str(p.relative_to(ROOT)): sha(p) for p in HERE.glob('*.py')}
    manifest = dict(started_at=now(), checkpoint=str(CHECKPOINT), checkpoint_sha256=sha(CHECKPOINT),
        checkpoint_kind='best', checkpoint_episode=800, train_counts=TRAIN_COUNTS,
        test_counts=dict(fcs=5, mcs=10, ev=args.evs), seeds=SEEDS, max_steps=HORIZON,
        greedy=True, device='cpu', torch_threads=1, raw_feature_mask='none',
        top_k=10, auxiliary_loss_computation=False, formal_reward_computation=False,
        critic_forward=False, training_or_finetuning=False, business_context_fields=5,
        normalization='training_references_frozen;no_clipping;ratios_use_actual_EV_total',
        raw_count_denominators=features.OPTIMIZED_SCHEMA['neighbor_count_maxima'],
        readout_count_denominators=[300, 14], profit_context_denominator=8000,
        feature_schema=features.OPTIMIZED_SCHEMA, source_sha256=source_files,
        shared_source_sha256=saved['source_sha256'], dataset=saved['dataset'], metrics=DEFINITIONS,
        scene_pairing='same seed, identical provider placements and shared EV prefix;reset matches may differ')
    write_json(output / 'manifest.json', manifest)
    rows, identities = [], []
    for index, seed in enumerate(SEEDS):
        row, identity, audit = rollout(policy, inference, args.evs, seed, audit=index == 0)
        write_csv(output / 'scenarios.csv', [row], append=True)
        rows.append(row)
        identities.append(dict(scenario_seed=seed, **identity))
        if audit is not None:
            write_json(output / 'graph_audit.json', audit)
        if index == 0 or (index+1) % 10 == 0:
            print(json.dumps(dict(evs=args.evs, complete=index+1, total=len(SEEDS),
                                  success=row['charge_success_rate']), allow_nan=False), flush=True)
    verify_sources()
    for relative, digest in source_files.items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Evaluation source changed while running')
    result = summarize(rows, METRICS)
    write_json(output / 'summary.json', result)
    write_csv(output / 'summary.csv', [result])
    write_json(output / 'scene_identities.json', identities)
    write_json(output / 'completed.json', dict(completed_at=now(), scenarios=100,
               evs=args.evs, checkpoint_episode=800, source_data_checkpoint_unchanged=True))
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    # Historical implementation above is not a valid Best880 loader.
    from evaluate_best880 import main as best880_main
    best880_main()
