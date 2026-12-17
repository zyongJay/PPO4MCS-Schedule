"""One rule/scale per interpreter; full initial-state parity against RL tests."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
from protocol import (CODE,ROOT,SEEDS,HORIZON,POLICIES,MCS_COUNTS,EV_COUNTS,
                      output,cell,references,verify_physics,now,sha,read_csv,
                      write_json,write_csv,summarize)


def bootstrap(policy,mcss,evs):
    if any(k in sys.modules for k in ('config','world')):
        raise RuntimeError('Each worker needs a fresh interpreter')
    config_record=verify_physics()
    sys.path.insert(0,str(ROOT/'demo')); sys.path.insert(0,str(ROOT))
    import config
    config.NUM_MCS,config.NUM_EV,config.NUM_FCS=mcss,evs,5
    from experiments.baselines.common.environment import RuleEngine,initial_world_hash
    from experiments.baselines.static.policy import StaticPolicy
    from experiments.baselines.random.policy import RandomPolicy
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost,business_metrics,METRICS,DEFINITIONS
    from paired_world import install
    generation=install(mcss)
    chosen={'static':StaticPolicy,'random':RandomPolicy}[policy]()
    return chosen,RuleEngine,initial_world_hash,MovementCost,business_metrics,METRICS,DEFINITIONS,config_record,generation


def rollout(context,policy,mcss,evs,seed,reference,steps=HORIZON):
    chosen,Engine,scene_hash,MovementCost,business_metrics,*_=context
    engine=Engine(seed,HORIZON)
    actual=scene_hash(engine.world)
    if actual!=reference['initial_world_sha256']:
        raise ValueError(f'Initial physical scene differs from RL:M{mcss}/EV{evs}/seed{seed}')
    if (len(engine.world.FCSs),len(engine.world.MCSs),len(engine.world.EVs))!=(5,mcss,evs):
        raise ValueError('Wrong physical counts')

    def forbidden(*args,**kwargs):
        raise RuntimeError('Rule test must not construct model observations/global states')

    for name in ('obs_mcs','obs_iev','build_global_state'):
        setattr(engine.world.obs_builder,name,forbidden)
    movement=MovementCost(); started=time.perf_counter()
    for _ in range(steps):
        done=engine.execute(engine.prepare(chosen)); movement.observe(engine.world)
        if done: break
    if engine.step!=steps: raise ValueError('Unexpected early termination')
    if policy=='static' and engine.world.mcs_dispatch_movement_kwh!=0:
        raise ValueError('Static performed proactive repositioning')
    row=dict(policy=POLICIES[policy],num_fcs=5,num_mcs=mcss,num_ev=evs,
             scenario_seed=seed,steps=steps,initial_world_sha256=actual,
             **business_metrics(engine.world,movement),rollout_seconds=time.perf_counter()-started)
    if row['success_count']+row['failure_count']+row['no_outcome_count']!=evs:
        raise ValueError('EV outcomes do not reconcile')
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',choices=POLICIES,required=True)
    parser.add_argument('--mcs',type=int,choices=MCS_COUNTS,required=True)
    parser.add_argument('--evs',type=int,choices=EV_COUNTS,required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    context=bootstrap(args.policy,args.mcs,args.evs)
    _,_,_,_,_,metrics,definitions,saved,generation=context
    ref,ref_hashes=references(args.mcs,args.evs)
    if args.check:
        old_scale=(args.mcs,args.evs)==(10,300)
        row=rollout(context,args.policy,args.mcs,args.evs,SEEDS[0],ref[0],HORIZON if old_scale else 8)
        if old_scale:
            path=ROOT/f'experiments/baselines/{args.policy}/results/formal_business_v2_seeds4100_4199_20261022/scenarios.csv'
            old=read_csv(path)[0]
            if row['initial_world_sha256']!=old['initial_world_sha256']:
                raise ValueError('Historical scene differs')
            for key in metrics:
                if not math.isclose(row[key],float(old[key]),rel_tol=0,abs_tol=1e-8):
                    raise ValueError('Historical policy metric mismatch: '+key)
        out=output(args.policy)/'validation'; out.mkdir(parents=True,exist_ok=True)
        write_json(out/f'm{args.mcs}_ev{args.evs}.json',dict(passed=True,checked_at=now(),
            full_initial_state_equal_to_RL=True,historical_full_scene_equal=old_scale,
            model_observations_forbidden=True,generation=generation,metrics=row))
        print(f'CHECK_PASSED {args.policy} M{args.mcs} EV{args.evs}',flush=True); return
    out=cell(args.policy,args.mcs,args.evs); out.mkdir(parents=True,exist_ok=False)
    source_files={str(p.relative_to(ROOT)):sha(p) for p in CODE.glob('*.py')}
    for relative in (f'experiments/baselines/{args.policy}/policy.py',
                     'experiments/baselines/common/environment.py',
                     'experiments/baselines/nodeonly/self_feature/evaluation/metrics.py'):
        source_files[relative]=sha(ROOT/relative)
    write_json(out/'manifest.json',dict(started_at=now(),policy=POLICIES[args.policy],
        test_counts=dict(fcs=5,mcs=args.mcs,ev=args.evs),seeds=SEEDS,max_steps=HORIZON,
        checkpoint=None,training=False,device='cpu',source_sha256=source_files,
        shared_source_sha256=saved['source_sha256'],dataset=saved['dataset'],generation=generation,
        reference_result_sha256=ref_hashes,initial_state_parity_required_every_scene=True,
        top_k=10,quasi_capacity=9,high_controller='unchanged fixed High and RechargeMatcher',
        selection='always Stay during Serve' if args.policy=='static' else 'uniform over legal IDs including Stay',
        random_uniform='default_rng(SeedSequence([scenario_seed,step,mcs_id,0])).random()',
        neural_forward=False,model_observations=False,neural_graph_construction=False,
        reward_computation=False,auxiliary_loss_computation=False,metrics=definitions))
    rows=[]
    for index,(seed,reference) in enumerate(zip(SEEDS,ref)):
        row=rollout(context,args.policy,args.mcs,args.evs,seed,reference)
        write_csv(out/'scenarios.csv',[row],append=True); rows.append(row)
        if index==0 or (index+1)%10==0:
            print(json.dumps(dict(policy=args.policy,mcs=args.mcs,evs=args.evs,
                                  complete=index+1,total=100,success=row['charge_success_rate'])),flush=True)
    verify_physics()
    for relative,digest in {**source_files,**ref_hashes}.items():
        if sha(ROOT/relative)!=digest: raise ValueError('Source/reference changed: '+relative)
    summary=summarize(args.policy,args.mcs,args.evs,rows,metrics)
    write_json(out/'summary.json',summary); write_csv(out/'summary.csv',[summary])
    write_json(out/'completed.json',dict(completed_at=now(),policy=POLICIES[args.policy],
        scenarios=100,num_mcs=args.mcs,num_ev=args.evs,initial_states_equal_to_RL=True,
        source_reference_dataset_unchanged=True))
    print('COMPLETE '+str(out),flush=True)


if __name__=='__main__': main()
