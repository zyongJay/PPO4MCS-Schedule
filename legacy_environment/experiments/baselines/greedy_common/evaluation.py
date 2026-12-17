"""Business-only greedy evaluation with the user-fixed seeds and metrics."""
from pathlib import Path
import argparse
import json
from unittest.mock import patch
import numpy as np
import torch
from experiments.baselines.common import bootstrap
from experiments.baselines.common.evaluation import (
    FIXED_SEEDS,validate_scenes,sha256,write_json,append_csv,now)
from experiments.baselines.common.environment import initial_world_hash
from experiments.baselines.greedy_common.environment import GreedyEngine
from experiments.baselines.nodeonly.self_feature.evaluation.metrics import (
    METRICS,PRIMARY,PROFIT_PARTS,DEFINITIONS,MovementCost,business_metrics)
from experiments.baselines.comparison.align_fixed100 import load_scenes,summarize,verify_files
from observation import ObservationBuilder
from node_features_v15 import OptimizedGraphSnapshotBuilder
from lo_reward import Ledger

ROOT=bootstrap.ROOT
BASELINES=ROOT/'experiments/baselines'
TAG='formal_business_v2_seeds4100_4199_20261022'
REFERENCE=BASELINES/'comparison/results/fixed100_latest_seeds4100_4199_20261022'


def guards():
    verify_files(REFERENCE)
    manifest=json.loads((REFERENCE/'manifest.json').read_text())
    result=dict(manifest['guards_sha256'])
    for family in ('greedy_common','greedy_emergency','greedy_gap'):
        result.update({str(p):sha256(p) for p in sorted((BASELINES/family).glob('*.py'))})
    merge=BASELINES/'comparison/with_greedy_fixed100.py'
    if merge.exists():result[str(merge)]=sha256(merge)
    for name in ('manifest.json','completed.json','summary.json','Nodeonly_scenarios.csv'):
        p=REFERENCE/name;result[str(p)]=sha256(p)
    return result


def verify_guards(expected):
    for path,digest in expected.items():
        if sha256(path)!=digest:raise ValueError('Changed source/reference: '+path)


def run(policy_class,output=None,*,seeds=FIXED_SEEDS,purpose='formal'):
    validate_scenes(seeds,200,purpose)
    torch.set_num_threads(1)
    policy=policy_class()
    expected=guards();verify_guards(expected)
    parent=BASELINES/policy.name/'results'
    output=(output or parent/TAG).resolve()
    if not output.is_relative_to(parent.resolve()):raise ValueError('Keep results under this baseline')
    if output.exists():raise ValueError('Refuse to overwrite existing results: '+str(output))
    reference={int(r['scenario_seed']):r for r in load_scenes(REFERENCE/'Nodeonly_scenarios.csv')}
    output.mkdir(parents=True)
    write_json(output/'manifest.json',dict(model=policy.display_name,policy=policy.name,
        started_at=now(),purpose=purpose,seeds=list(seeds),max_steps=200,
        selection=policy.score_definition,action_set='same safety-filtered urgency TopK: Stay plus up to9 quasi',
        tie_break='retain original TopK order: urgency descending, distance ascending, EV ID ascending',
        stay='only if no legal quasi',stochastic=False,
        unused_interface_uniform='stateless uniform ignored by deterministic greedy selector',
        controller='unchanged RuleEngine fixed High, phase clock, recharge and global IEV matching',
        observations_constructed=False,graph_construction=False,neural_forward=False,
        reward_computation=False,learning=False,mcs_cost_components_saved=False,
        definitions=DEFINITIONS,primary_metrics=list(PRIMARY),profit_parts=list(PROFIT_PARTS),
        initial_world_reference=str(REFERENCE/'Nodeonly_scenarios.csv'),source_sha256=expected))
    rows=[]
    with patch.object(ObservationBuilder,'obs_mcs',side_effect=AssertionError('Constructed observations')),\
         patch.object(ObservationBuilder,'build_global_state',side_effect=AssertionError('Constructed global state')),\
         patch.object(OptimizedGraphSnapshotBuilder,'build',side_effect=AssertionError('Constructed graph')),\
         patch.object(torch.nn.Module,'__call__',side_effect=AssertionError('Called neural network')),\
         patch.object(Ledger,'__init__',side_effect=AssertionError('Computed reward')):
        for index,seed in enumerate(seeds,1):
            engine=GreedyEngine(seed,200)
            scene_hash=initial_world_hash(engine.world)
            if scene_hash!=reference[seed]['initial_world_sha256']:raise RuntimeError('Initial scene mismatch')
            movement=MovementCost()
            while True:
                done=engine.execute(engine.prepare(policy));movement.observe(engine.world)
                if done:break
            if engine.step!=200:raise RuntimeError('Wrong horizon')
            row=dict(model=policy.display_name,checkpoint_episode='',scenario_seed=seed,steps=engine.step,
                     initial_world_sha256=scene_hash,**business_metrics(engine.world,movement))
            append_csv(output/'scenarios.csv',[row]);rows.append(row)
            print(json.dumps(dict(model=policy.display_name,completed=index,total=len(seeds),
                seed=seed,success=row['charge_success_rate'],net_profit=row['total_ev_charging_net_profit'])),flush=True)
    verify_guards(expected)
    summary=summarize(policy.display_name,rows)
    append_csv(output/'summary.csv',[summary]);write_json(output/'summary.json',summary)
    write_json(output/'completed.json',dict(completed_at=now(),scenarios=len(seeds),steps_per_scene=200,
        initial_worlds_paired=True,source_and_reference_unchanged=True,
        files_sha256={p.name:sha256(p) for p in sorted(output.iterdir()) if p.is_file()}))
    return output


def main(policy_class,argv=None):
    parser=argparse.ArgumentParser(description=policy_class.__doc__)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--limit',type=int,default=100)
    parser.add_argument('--purpose',choices=('formal','smoke'),default='formal')
    args=parser.parse_args(argv)
    if not 1<=args.limit<=100:parser.error('limit must be1..100')
    run(policy_class,args.output_dir,seeds=FIXED_SEEDS[:args.limit],purpose=args.purpose)
