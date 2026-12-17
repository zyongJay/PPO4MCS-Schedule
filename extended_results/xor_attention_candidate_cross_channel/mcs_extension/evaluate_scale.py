"""Independent generalized worker for the extra MCS scaling experiment."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parent
sys.path.insert(0,str(CODE.parent))
from protocol import (ROOT,HERE,CHECKPOINT,REFERENCE,SEEDS,TRAIN_COUNTS,HORIZON,EV_COUNTS,MODEL,EPISODE,
                      directory,now,sha,verify_sources,read_csv,write_csv,write_json,summarize)


def load_policy(mcss,evs):
    if any(name in sys.modules for name in ('config','world','node_features_v15')):
        raise RuntimeError('Requires a fresh interpreter')
    saved,_ = verify_sources()
    sys.path.insert(0,str(ROOT/'demo')); sys.path.insert(0,str(ROOT))
    import config
    config.NUM_EV,config.NUM_MCS,config.NUM_FCS = evs,mcss,5
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest'); torch.manual_seed(42)
    payload = torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    if (payload['model'] != MODEL
            or payload['version'] != 'candidate_cross_channel_v1_withprior_ppo_only'
            or payload['metadata']['episode'] != EPISODE
            or payload['raw_features']['node_counts'] != TRAIN_COUNTS):
        raise ValueError('Wrong checkpoint')
    cfg = payload['metadata']['config']
    if (cfg['success_coef'],cfg['edge_coef'],cfg['auxiliary_objective'],cfg['raw_feature_mask'],cfg['readout_version']) != (
            0,0,'none','none','candidate_cross_channel_v1'):
        raise ValueError('Wrong policy configuration')
    import node_features_v15 as features
    features.OPTIMIZED_SCHEMA['neighbor_count_maxima'] = deepcopy(payload['raw_features']['neighbor_count_maxima'])
    expected = deepcopy(payload['raw_features'])
    expected['node_counts'] = dict(mcs=mcss,fcs=5,ev=evs)
    if features.OPTIMIZED_SCHEMA != expected:
        raise ValueError('Feature semantics changed beyond node counts')
    from experiments.candidate_cross_channel_v1 import model,inference
    inference.runtime.require_config(cfg)
    original_geometry = model.geometry

    def frozen_geometry(encoded,candidates):
        geo = original_geometry(encoded,candidates)
        frozen = torch.stack((geo['demand_mask'].sum(-1).to(candidates.dtype).log1p()/math.log1p(300),
                              geo['supply_mask'].sum(-1).to(candidates.dtype).log1p()/math.log1p(14)),-1)
        if (mcss,evs)==(10,300) and not torch.equal(geo['counts'],frozen):
            raise ValueError('Reference normalization changed')
        geo['counts'] = frozen
        return geo

    model.geometry = frozen_geometry
    actor = model.Actor(); actor.load_state_dict(payload['actor'],strict=True)
    if any(not torch.equal(v,payload['actor'][k]) for k,v in actor.state_dict().items()):
        raise ValueError('Actor parameters changed')
    if sum(p.numel() for p in actor.parameters()) != 65221:
        raise ValueError('Parameter count changed')
    actor.requires_grad_(False); actor.eval(); inference.runtime.require_enabled_counts()
    from paired_world import install
    generation = install(mcss)
    return inference.InferenceAgent(actor,'cpu'),inference,features,saved,generation


def identity(world):
    def digest(value):
        return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result = dict(fcs_positions_sha256=digest([(f.id,f.pos) for f in world.FCSs]))
    for count in (10,20,30,40,50):
        if count <= len(world.MCSs):
            result[f'mcs_prefix_{count}_sha256'] = digest([(m.id,m.pos) for m in world.MCSs[:count]])
    for count in EV_COUNTS:
        if count <= len(world.EVs):
            result[f'ev_prefix_{count}_sha256'] = digest([
                (e.id,e.pos,e.remain,e.need_power,e.track,e.track_index) for e in world.EVs[:count]])
    return result


def audit(engine,policy,features,mcss,evs):
    import numpy as np
    import torch
    from experiments.candidate_cross_channel_v1 import model
    if (len(engine.world.FCSs),len(engine.world.MCSs),len(engine.world.EVs)) != (5,mcss,evs):
        raise ValueError('Wrong world size')
    graph,mi,ei = engine.world.obs_builder.graph_builder.build()
    if len(mi)!=mcss or len(ei)!=evs:
        raise ValueError('Truncated graph mapping')
    states = torch.as_tensor(np.stack([np.r_[np.float32(i),graph] for i in (0,mcss-1)]))
    encoder = policy.actor.graph_encoder
    _,mcs,fcs,ev,packed = encoder.unpack(states)
    if (mcs.shape[1:],fcs.shape[1:],ev.shape[1:]) != ((mcss,18),(5,10),(evs,13)):
        raise ValueError('Wrong raw feature shapes')
    with torch.inference_mode():
        encoded = encoder.stages(states)
        if encoded.second_b.shape != (2,mcss+5+evs,32) or encoded.second_u.shape != encoded.second_b.shape:
            raise ValueError('Wrong XOR channel shape')
        candidates = torch.zeros((2,1,10)); candidates[...,6]=-1; candidates[...,7]=1
        geo = model.geometry(encoded,candidates)
        expected = torch.stack((geo['demand_mask'].sum(-1).float().log1p()/math.log1p(300),
                                geo['supply_mask'].sum(-1).float().log1p()/math.log1p(14)),-1)
        torch.testing.assert_close(geo['counts'],expected,rtol=0,atol=0)
        context = torch.zeros((2,5)); context[:,0]=1
        logits,_ = policy.actor(states,candidates,context)
        if logits.shape!=(2,1) or not torch.isfinite(logits).all():
            raise ValueError('Actor could not read the last MCS')
    return dict(physical_counts=dict(fcs=5,mcs=mcss,ev=evs),graph_nodes=mcss+5+evs,
                policy_state_width=len(graph)+1,last_mcs_index_tested=mcss-1,
                actor_parameters=65221,strict_weight_loading=True,
                raw_count_denominators=features.OPTIMIZED_SCHEMA['neighbor_count_maxima'],
                readout_count_denominators=[300,14],persistent_XOR_channels=True)


def rollout(policy,inference,features,mcss,evs,seed,steps=HORIZON,check_graph=False):
    from experiments.baselines.common.environment import initial_world_hash
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost,business_metrics
    engine = inference.InferenceEngine(seed,HORIZON)
    scene_hash = initial_world_hash(engine.world); exogenous=identity(engine.world)
    graph_audit = audit(engine,policy,features,mcss,evs) if check_graph else None
    movement=MovementCost(); started=time.perf_counter()
    for _ in range(steps):
        done=engine.execute(engine.prepare(policy)); movement.observe(engine.world)
        if done: break
    if engine.step!=steps: raise ValueError('Early termination')
    row=dict(policy=MODEL,checkpoint_kind='best',checkpoint_episode=EPISODE,
             num_fcs=5,num_mcs=mcss,num_ev=evs,scenario_seed=seed,steps=steps,
             initial_world_sha256=scene_hash,**business_metrics(engine.world,movement),
             rollout_seconds=time.perf_counter()-started)
    return row,exogenous,graph_audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mcs',type=int,choices=(10,20,30,40,50),required=True)
    parser.add_argument('--evs',type=int,choices=EV_COUNTS,required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    policy,inference,features,saved,generation=load_policy(args.mcs,args.evs)
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import METRICS,DEFINITIONS
    if args.check:
        reference=(args.mcs,args.evs)==(10,300)
        row,exogenous,graph=rollout(policy,inference,features,args.mcs,args.evs,4100,
                                  HORIZON if reference else 8,check_graph=True)
        baseline=json.loads((HERE/'validation/ev_500.json').read_text())['exogenous_identity']
        if exogenous['mcs_prefix_10_sha256'] != baseline['mcs_positions_sha256']:
            raise ValueError('Reference MCS placements changed')
        for key in ('fcs_positions_sha256',*[f'ev_prefix_{n}_sha256' for n in (100,200,300,400,500) if n<=args.evs]):
            if exogenous[key]!=baseline[key]: raise ValueError('Exogenous scene changed: '+key)
        if reference:
            old=read_csv(REFERENCE/'scenarios.csv')[0]
            if row['initial_world_sha256']!=old['initial_world_sha256']:
                raise ValueError('Reference full-world mismatch')
            for k in METRICS:
                if not math.isclose(row[k],float(old[k]),rel_tol=0,abs_tol=1e-8):
                    raise ValueError('Reference metric mismatch: '+k)
        out=HERE/'validation/mcs_extension'; out.mkdir(parents=True,exist_ok=True)
        write_json(out/f'm{args.mcs}_ev{args.evs}.json',dict(passed=True,checked_at=now(),
            generation=generation,audit=graph,exogenous_identity=exogenous,metrics=row,
            historical_metrics_equal=reference))
        print(f'CHECK_PASSED M={args.mcs} EV={args.evs}',flush=True); return
    if args.mcs==10 and args.evs<=500: raise ValueError('Reuse completed M10 results')
    out=directory(args.evs,args.mcs); out.mkdir(exist_ok=False)
    sources={str(p.relative_to(ROOT)):sha(p) for p in (*CODE.glob('*.py'),HERE/'protocol.py',HERE/'plot_results.py')}
    write_json(out/'manifest.json',dict(started_at=now(),checkpoint=str(CHECKPOINT),
        checkpoint_sha256=sha(CHECKPOINT),checkpoint_episode=800,checkpoint_kind='best',
        train_counts=TRAIN_COUNTS,test_counts=dict(fcs=5,mcs=args.mcs,ev=args.evs),
        seeds=SEEDS,max_steps=HORIZON,greedy=True,device='cpu',torch_threads=1,
        top_k=10,raw_feature_mask='none',normalization='frozen_training_references;no_clipping',
        raw_count_denominators=[300,300,10,15],readout_count_denominators=[300,14],
        profit_context_denominator=8000,ratios_use_actual_EV_total=True,
        generation=generation,source_sha256=sources,shared_source_sha256=saved['source_sha256'],
        dataset=saved['dataset'],metrics=DEFINITIONS,training_or_finetuning=False,
        critic_forward=False,formal_reward_computation=False,auxiliary_loss_computation=False))
    rows=[]; identities=[]
    for index,seed in enumerate(SEEDS):
        row,exogenous,graph=rollout(policy,inference,features,args.mcs,args.evs,seed,check_graph=index==0)
        write_csv(out/'scenarios.csv',[row],append=True); rows.append(row)
        identities.append(dict(scenario_seed=seed,**exogenous))
        if graph is not None: write_json(out/'graph_audit.json',graph)
        if index==0 or (index+1)%10==0:
            print(json.dumps(dict(mcs=args.mcs,evs=args.evs,complete=index+1,total=100,
                                  success=row['charge_success_rate'])),flush=True)
    verify_sources()
    for path,digest in sources.items():
        if sha(ROOT/path)!=digest: raise ValueError('Evaluation source changed: '+path)
    summary=summarize(rows,METRICS)
    write_json(out/'summary.json',summary); write_csv(out/'summary.csv',[summary])
    write_json(out/'scene_identities.json',identities)
    write_json(out/'completed.json',dict(completed_at=now(),scenarios=100,num_mcs=args.mcs,
        num_ev=args.evs,checkpoint_episode=800,source_data_checkpoint_unchanged=True))
    print('COMPLETE '+str(out),flush=True)


if __name__=='__main__':
    from evaluate_best880 import main as best880_main
    best880_main()
