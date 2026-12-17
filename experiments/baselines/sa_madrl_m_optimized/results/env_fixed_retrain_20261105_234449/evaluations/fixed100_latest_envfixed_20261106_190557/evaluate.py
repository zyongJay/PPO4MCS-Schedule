"""SGAT Best240 Actor-only fixed100 evaluation in the corrected shared environment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import csv
from datetime import datetime
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE/'plan.json').read_text())
ROOT = Path(PLAN['root'])
sys.path.insert(0,str(ROOT))
KEY=KIND=JOB=OUT=None


def configure(key,kind):
    global KEY,KIND,JOB,OUT
    KEY,KIND=key,kind
    JOB=next(j for j in PLAN['jobs'] if j['key']==key)
    OUT=Path(JOB['outputs'][kind])


PRIMARY = ('charge_success_rate', 'total_ev_charging_net_profit',
           'avg_fcs_idle_time_min', 'avg_mcs_idle_time_min',
           'avg_mcs_movement_cost', 'avg_mcs_ev_charging_revenue',
           'avg_ev_detour_distance_km', 'avg_ev_charging_delay_min')
LABELS = ('成功率', 'FCS+MCS总净收益', 'FCS平均空闲时间', 'MCS平均空闲时间',
          'MCS平均移动损耗', 'MCS平均充电收益（销售收入）', 'EV平均绕行距离', 'EV平均等待时间')
UNITS = ('比例', '元/场景', '分钟/FCS', '分钟/MCS', '元/MCS', '元/MCS', '公里/已匹配EV', '分钟/已终止EV')
EXTRA = ('avg_mcs_movement_energy_kwh', 'avg_mcs_movement_distance_km',
         'avg_mcs_ev_charging_profit', 'avg_mcs_ev_charging_net_profit',
         'legacy_avg_ev_detour_distance_km')
POLICIES = {}


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def write_csv(path, rows):
    path = Path(path)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def actor_hash(actor):
    h = hashlib.sha256()
    for k, v in actor.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def imports():
    import importlib
    import torch
    train=importlib.import_module(JOB['module'])
    package=JOB['module'].removesuffix('.train')
    inference=importlib.import_module(package+'.inference')
    InferenceAgent=(importlib.import_module(package+'.agent').InferenceAgent
                    if KEY=='sa_madrl_m_optimized' else inference.InferenceAgent)
    from core import EV,euclidean_distance
    from world import World
    from experiments.baselines.common.environment import initial_world_hash
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost,business_metrics,DEFINITIONS
    from metrics_v15_xorsgcn import episode_business_metrics
    import config
    return locals()


def reference_rows():
    with Path(PLAN['reference']).open() as stream:
        rows=[r for r in csv.DictReader(stream) if r['policy']==PLAN['reference_policy']]
    assert [int(r['seed']) for r in rows]==PLAN['seeds']
    return {int(r['seed']):r for r in rows}


def network(policy):return policy.online if KEY=='sa_madrl_m_optimized' else policy.actor


def prepare():
    from dataclasses import asdict
    assert PLAN['seeds']==list(range(4100,4200)) and PLAN['horizon']==200
    m=imports();train=m['train'];config=m['config'];run=Path(JOB['run'])
    saved=json.loads((run/'config.json').read_text());done=json.loads((run/'completed.json').read_text())
    assert (saved['episodes'],done['episode'],saved['max_steps'],saved['seed'],saved['eval_seed'],saved['eval_count'])==(1500,1500,200,42,4000,16)
    current=train.source_hashes();assert saved['source_sha256']==current
    assert (config.NUM_EV,config.NUM_MCS,config.NUM_FCS)==(300,10,5)
    assert sha(saved['dataset']['path'])==saved['dataset']['sha256']
    assert sha(PLAN['reference'])==PLAN['reference_sha256']
    assert not set(PLAN['seeds']).intersection(range(saved['seed'],saved['seed']+saved['episodes']))
    assert not set(PLAN['seeds']).intersection(range(saved['eval_seed'],saved['eval_seed']+saved['eval_count']))
    info=dict(JOB['checkpoints'][KIND]);info['checkpoint']=info.pop('path');info['checkpoint_sha256']=info.pop('sha256')
    assert info['episode']==(done['selection']['selected_episode'] if KIND=='best' else 1500)
    assert sha(info['checkpoint'])==info['checkpoint_sha256']
    policy,meta=m['InferenceAgent'].load(info['checkpoint'],'cpu')
    assert meta['episode']==info['episode'] and meta['source_sha256']==current
    assert all(saved[k]==v for k,v in meta['config'].items())
    audit=json.loads((ROOT/'docs/baselines_env_fixed_queue_20261105/audits'/f'{KEY}.json').read_text())
    assert meta['config']==audit['config']
    assert all(m['torch'].isfinite(v).all() for v in network(policy).state_dict().values())
    assert len(reference_rows())==100
    ref_manifest=json.loads((Path(PLAN['reference']).parent/'manifest.json').read_text())
    assert saved['dataset']==ref_manifest['dataset']
    assert all(current[p]==h for p,h in ref_manifest['current_source_sha256'].items()
               if p.startswith('demo/') or p.startswith('experiments/local_outcome_v1/'))
    forecaster=None
    if KEY=='mfcscn':
        from experiments.baselines.mfcscn.forecasting.adapter import load_forecaster
        predictor=load_forecaster(run/'forecaster')
        assert predictor.digest==saved['forecaster_metadata_sha256']==meta['forecaster_metadata_sha256']
        assert predictor.metadata['model_sha256']==saved['forecaster_model_sha256']==meta['forecaster_model_sha256']
        forecaster=dict(directory=str(predictor.directory),metadata_sha256=predictor.digest,model_sha256=predictor.metadata['model_sha256'])
    sources=dict(current)
    for module in list(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename:
            p=Path(filename).resolve()
            if p.suffix=='.py' and p.is_file() and p.is_relative_to(ROOT) and not p.is_relative_to(ROOT/'.venv'):
                sources[str(p.relative_to(ROOT))]=sha(p)
    label=KEY+'_'+KIND
    definitions=dict(m['DEFINITIONS'],avg_mcs_movement_cost='actual movement energy * RC_PRICE / MCS count; all travel, no repeated net-profit deduction',
        avg_mcs_ev_charging_revenue='MCS EV charging sales revenue / MCS count',avg_ev_detour_distance_km='extra geometric distance via charger from actual EV position at match, averaged over matched EVs',
        legacy_avg_ev_detour_distance_km='unchanged physical matching formula, retained for equality check')
    OUT.mkdir(parents=True,exist_ok=False)
    manifest=dict(started_at=now(),protocol='baseline_best_latest_fixed100_repaired_environment_v1',model=JOB['label'],key=KEY,kind=KIND,
        policies={label:info},seeds=PLAN['seeds'],horizon=200,counts=dict(ev=300,mcs=10,fcs=5),device='cpu',greedy=True,workers=PLAN['workers'],torch_threads_per_worker=1,
        primary_metrics=[dict(field=k,label=l,unit=u) for k,l,u in zip(PRIMARY,LABELS,UNITS)],definitions=definitions,
        current_source_sha256=sources,dataset=saved['dataset'],evaluator_sha256=sha(__file__),forecaster=forecaster,
        reference=dict(path=PLAN['reference'],policy=PLAN['reference_policy'],sha256=PLAN['reference_sha256']),
        matching_formula_unchanged=True,new_training_sources_equal_current=True,electric_distribution=dict(mean=config.EV_POWER_MEAN,std=config.EV_POWER_STD),
        formal_reward_computation=False,formal_critic_or_target_forward=False,optimizer_updates=False)
    write_json(OUT/'manifest.json',manifest)
    for path in sources:
        dst=OUT/'source_snapshot'/path;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,dst)
    shutil.copy2(__file__,OUT/'evaluate.py');shutil.copy2(HERE/'plan.json',OUT/'plan.json')


def initialize_worker(key,kind):
    global M,POLICIES,MANIFEST,FORECASTER
    configure(key,kind)
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    M=imports();torch=M['torch'];torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest');torch.manual_seed(42)
    MANIFEST=json.loads((OUT/'manifest.json').read_text());FORECASTER=None
    if KEY=='mfcscn':
        from experiments.baselines.mfcscn.forecasting.adapter import load_forecaster
        FORECASTER=load_forecaster(MANIFEST['forecaster']['directory'])
        assert FORECASTER.digest==MANIFEST['forecaster']['metadata_sha256']
    POLICIES={}
    for label,info in MANIFEST['policies'].items():
        assert sha(info['checkpoint'])==info['checkpoint_sha256']
        policy,meta=M['InferenceAgent'].load(info['checkpoint'],'cpu');assert meta['episode']==info['episode']
        net=network(policy);net.requires_grad_(False);net.eval()
        POLICIES[label]=(policy,actor_hash(net))
    os.chdir(ROOT/'demo')


def make_engine(seed):
    args=[seed,200]
    if KEY=='mfcscn':args.append(FORECASTER)
    if KEY=='sa_madrl_m_optimized':
        args.append(json.loads((Path(JOB['run'])/'config.json').read_text())['distance_floor_km'])
    return M['inference'].InferenceEngine(*args)




def evaluate_pair(seed, repeat=False):
    result=[]; events_all=[]
    World,EV=M['World'],M['EV'];distance=M['euclidean_distance'];config=M['config']
    for label,(policy,weight_hash) in POLICIES.items():
        info=MANIFEST['policies'][label]
        current_step=0;events=[];reset_calls=[];constructed=[]
        original_target=EV.set_target;original_reset=World.reset_world;original_init=World.init_world

        def record_init(world):
            original_init(world)
            constructed.append(hashlib.sha256(canonical([(e.id,e.pos,e.remain,e.track,e.total_distance) for e in world.EVs])).hexdigest())

        def reset(world):
            with ExitStack() as stack:
                import numpy as np
                import pandas as pd
                stack.enter_context(patch.object(np.random,'normal',side_effect=AssertionError('Second EV energy draw')))
                stack.enter_context(patch.object(pd,'read_csv',side_effect=AssertionError('Second CSV read')))
                original_reset(world)
            assert all(e.remain==world._initial_ev_remain_kwh[e.id] and e.pos==e.track[0] for e in world.EVs)
            reset_calls.append(True)

        def capture(ev,obj,provider_id,provider_type,charge_pos,charge_power_kwh,charge_time_min,detour_dist_km):
            p=list(ev.pos);t=list(ev.track[ev.track_index]);u=list(ev.track[min(ev.track_index+1,len(ev.track)-1)])
            actual=(distance(*p,*charge_pos)+distance(*charge_pos,*u)-distance(*p,*u))/1000.
            legacy=float(detour_dist_km);gap=distance(*p,*t)/1000.
            assert actual>=-1e-8 and gap<=1e-8 and abs(actual-legacy)<=1e-8
            value=original_target(ev,obj,provider_id,provider_type,charge_pos,charge_power_kwh,charge_time_min,detour_dist_km)
            events.append(dict(policy=label,seed=seed,step=current_step,ev_id=ev.id,provider_type=provider_type,provider_id=provider_id,
                actual_detour_km=max(actual,0.),legacy_detour_km=legacy,position_track_gap_km=gap,
                absolute_detour_difference_km=abs(actual-legacy),charge_kwh=float(charge_power_kwh)))
            return value

        started=time.perf_counter()
        with patch.object(World,'init_world',record_init),patch.object(World,'reset_world',reset),patch.object(EV,'set_target',capture):
            engine=make_engine(seed)
            initial=M['initial_world_hash'](engine.world)
            energies=[float(e.remain) for e in engine.world.EVs]
            assert len(reset_calls)==1 and len(constructed)==1
            assert all(e.pos==e.track[e.track_index] for e in engine.world.EVs)
            movement=M['MovementCost']();movement_energy=0.;movement_distance=0.;trace=hashlib.sha256()
            for _ in range(200):
                assert all(e.pos==e.track[e.track_index] for e in engine.world.EVs if not e.is_charged)
                prepared=engine.prepare(policy);trace.update(canonical(prepared.actions))
                current_step=engine.step+1
                done=engine.execute(prepared);movement.observe(engine.world)
                movement_energy+=sum(e['movement_energy_kwh'] for e in engine.world.mcs_step_events.values())
                movement_distance+=sum(e['movement_distance_km'] for e in engine.world.mcs_step_events.values())
                if done: break
            assert engine.step==200
            world=engine.world;full=M['episode_business_metrics'](world)
            metrics={**full,**M['business_metrics'](world,movement)}
            assert len(events)==int(metrics['success_count'])==len({e['ev_id'] for e in events})
            n=len(world.MCSs)
            metrics.update(avg_mcs_movement_cost=movement.value/n,
                avg_mcs_movement_energy_kwh=movement_energy/n,avg_mcs_movement_distance_km=movement_distance/n,
                avg_mcs_ev_charging_revenue=full['mcs_ev_charging_revenue']/n,
                avg_mcs_ev_charging_profit=full['mcs_ev_charging_profit']/n,
                avg_mcs_ev_charging_net_profit=full['mcs_ev_charging_net_profit']/n,
                avg_ev_detour_distance_km=sum(e['actual_detour_km'] for e in events)/len(events),
                legacy_avg_ev_detour_distance_km=sum(e['legacy_detour_km'] for e in events)/len(events))
            if KEY=='mfcscn':metrics.update(world.obs_builder.forecast.errors.metrics())
            assert math.isclose(movement_energy*config.RC_PRICE,movement.value,abs_tol=1e-7)
            assert all(math.isfinite(float(metrics[k])) for k in PRIMARY+EXTRA)
            import numpy as np
            row=dict(policy=label,seed=seed,checkpoint_episode=info['episode'],steps=engine.step,
                num_ev=len(world.EVs),num_mcs=n,num_fcs=len(world.FCSs),initial_world_sha256=initial,
                constructor_sha256=constructed[0],action_trace_sha256=trace.hexdigest(),
                initial_energy_mean_kwh=float(np.mean(energies)),initial_energy_std_kwh=float(np.std(energies)),
                initial_success_count=engine.initial['success_count'],initial_failure_count=engine.initial['failure_count'],
                initial_track_mismatch_count=0,reset_calls=1,second_ev_sample_count=0,
                max_detour_difference_km=max(e['absolute_detour_difference_km'] for e in events),
                max_matching_track_gap_km=max(e['position_track_gap_km'] for e in events),**metrics,
                rollout_seconds=time.perf_counter()-started)
        assert actor_hash(network(policy))==weight_hash
        result.append(row);events_all.extend(events)
    assert len(result)==1
    reference=reference_rows()[seed]
    for key in ('initial_world_sha256','constructor_sha256','initial_energy_mean_kwh','initial_energy_std_kwh','initial_success_count','initial_failure_count'):
        assert str(result[0][key])==str(reference[key]),(seed,key,result[0][key],reference[key])
    folder=OUT/('repeat' if repeat else 'scenes')
    folder.mkdir(exist_ok=True)
    write_json(folder/f'seed{seed}.json',result)
    write_csv(folder/f'seed{seed}_matches.csv',events_all)
    return result


def stable_row(row):return {k:v for k,v in row.items() if k!='rollout_seconds'}


def native_parity():
    import importlib
    import numpy as np
    from experiments.baselines.common.test_baselines import physical_state
    from lo_reward import RewardConfig
    info=MANIFEST['policies'][KEY+'_'+KIND]
    train=M['train'];cfg=json.loads((Path(JOB['run'])/'config.json').read_text())
    if KEY=='sa_madrl_m_optimized':native,_,_=train.Agent.load(info['checkpoint'],'cpu')
    elif KEY=='mfcscn':native,_=train.Agent.load(info['checkpoint'],'cpu',forecaster=FORECASTER)
    else:native,_=train.Agent.load(info['checkpoint'],'cpu')
    engine_modules={'gat_mappo':('experiments.baselines.gat_d3qn.environment','TrainingEngine'),
        'nodeonly':('experiments.baselines.nodeonly.environment','NodeTrainingEngine'),
        'mfcscn':('experiments.baselines.mfcscn.environment.local','TrainingEngine'),
        'sa_madrl_m_optimized':('experiments.baselines.sa_madrl_m_optimized.environment','TrainingEngine')}
    module,name=engine_modules[KEY];engine_class=getattr(importlib.import_module(module),name)
    extra=[FORECASTER] if KEY=='mfcscn' else [cfg['distance_floor_km']] if KEY=='sa_madrl_m_optimized' else []
    mine=make_engine(4100);reference=engine_class(4100,200,RewardConfig(**cfg['reward']),*extra)
    policy=POLICIES[KEY+'_'+KIND][0];recorded={};decisions=0
    class Record:
        def choose(self,observations,remaining_time):
            recorded['observations']=observations
            recorded['actions']=policy.choose(observations,remaining_time)
            recorded['remaining_time']=remaining_time
            return recorded['actions']
    class Native:
        def decide(self,observations,global_state,context,uniforms,*,greedy=False):
            nonlocal decisions
            assert len(observations)==len(recorded['observations'])
            assert np.isclose(context[0],recorded['remaining_time'])
            for a,b in zip(observations,recorded['observations']):
                for field in ('low_self_state','low_candidates','low_candidate_mask','candidate_ids','mf_features'):
                    assert (field in a)==(field in b)
                    if field in a:np.testing.assert_array_equal(a[field],b[field])
                decisions+=1
            result=native.decide(observations,global_state,context,uniforms,greedy=True)
            assert result[0]==recorded['actions']
            return result
    for _ in range(200):
        a=mine.prepare(Record());b=reference.prepare(Native(),greedy=True)
        stripped=[{k:v for k,v in action.items() if k not in ('low_decision_id','low_candidate_priority_reward')} for action in b.actions]
        assert a.actions==stripped,('Native/inference action mismatch',mine.step)
        assert mine.execute(a)==reference.execute(b)
        left,right=physical_state(mine),physical_state(reference)
        # MFCSCN's training engine adds read-only KPI diagnostics to current.
        # Compare the common business fields and every physical field exactly.
        left['current']=M['episode_business_metrics'](mine.world)
        right['current']=M['episode_business_metrics'](reference.world)
        assert left==right
    assert mine.step==reference.step==200 and not hasattr(mine,'ledger')
    if KEY=='mfcscn':assert mine.world.obs_builder.forecast.errors.metrics()==reference.world.obs_builder.forecast.errors.metrics()
    return dict(seed=4100,steps=200,decisions=decisions,native_actions_observations_and_physics_equal=True)


def finish(results):
    import numpy as np
    rows=[results[s][0] for s in PLAN['seeds']]
    assert len(rows)==100 and [r['seed'] for r in rows]==PLAN['seeds']
    write_csv(OUT/'scenarios.csv',rows)
    info=MANIFEST['policies'][KEY+'_'+KIND]
    summary=dict(model=JOB['label'],policy=KEY+'_'+KIND,checkpoint_kind=KIND,checkpoint_episode=info['episode'],scenarios=100)
    excluded=('seed','checkpoint_episode','steps','num_ev','num_mcs','num_fcs','rollout_seconds')
    for key,value in rows[0].items():
        if isinstance(value,(int,float)) and key not in excluded:
            values=np.asarray([r[key] for r in rows],dtype=float);assert np.isfinite(values).all()
            summary[key]=float(values.mean());summary[key+'_std_across_scenarios']=float(values.std())
    write_csv(OUT/'summary.csv',[summary]);write_json(OUT/'summary.json',summary)
    with (OUT/'matching_events.csv').open('w',newline='') as dest:
        for index,seed in enumerate(PLAN['seeds']):
            with (OUT/'scenes'/f'seed{seed}_matches.csv').open() as src:
                header=next(src)
                if index==0:dest.write(header)
                shutil.copyfileobj(src,dest)
    manifest=json.loads((OUT/'manifest.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in manifest['current_source_sha256'].items())
    assert sha(manifest['dataset']['path'])==manifest['dataset']['sha256']
    assert sha(PLAN['reference'])==manifest['reference']['sha256']
    assert sha(info['checkpoint'])==info['checkpoint_sha256']
    if manifest['forecaster']:
        assert sha(Path(manifest['forecaster']['directory'])/'lightgbm.txt')==manifest['forecaster']['model_sha256']
        assert sha(Path(manifest['forecaster']['directory'])/'metadata.json')==manifest['forecaster']['metadata_sha256']
    lines=[f"# {JOB['label']} {KIND}（第{info['episode']}轮）：修复环境固定100场测试",'',
        'seed4100–4199，每场200步；300EV、10MCS、5FCS；CPU greedy。每场指标等权平均100场。',
        '已核验初值与修复环境XORSGAT固定100场一致；无轨迹错位及二次电量采样，逐笔绕行距离新旧口径相同。',
        '正式测试仅Actor或online Q，无Critic/target前向、训练奖励或优化器更新；预检查另核验原生训练入口200步一致性。','',
        '| 指标 | 均值 | 场景标准差 | 单位 |','| --- | ---: | ---: | --- |']
    for k,label,unit in zip(PRIMARY,LABELS,UNITS):
        scale=100 if k=='charge_success_rate' else 1
        lines.append(f"| {label} | {summary[k]*scale:.4f} | {summary[k+'_std_across_scenarios']*scale:.4f} | {'%' if scale==100 else unit} |")
    lines+=['','MCS充电收益沿用销售收入口径，另存订单利润及净利润；移动损耗为实际移动能耗×电价/MCS数量，不重复扣减净收益。',
        '等待为匹配/失败前等待，不含行驶及充电；绕行距离按已匹配EV平均。另存移动kWh、公里及每笔匹配明细。',
        'summary.csv/json为完整指标均值与场景总体标准差；scenarios.csv为100条正式场景记录。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    names=('manifest.json','scenarios.csv','summary.csv','summary.json','matching_events.csv','REPORT.md','preflight.json')
    write_json(OUT/'completed.json',dict(completed_at=now(),model=JOB['label'],kind=KIND,checkpoint_episode=info['episode'],scenarios=100,steps=200,
        initial_states_match_fixed100_reference=True,deterministic_repeat_passed=True,source_dataset_weights_unchanged=True,
        primary_metrics=list(PRIMARY),max_detour_difference_km=max(r['max_detour_difference_km'] for r in rows),
        files_sha256={n:sha(OUT/n) for n in names}))
    print('COMPLETE '+str(OUT),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--key',required=True);parser.add_argument('--kind',choices=('best','latest'),required=True)
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args();configure(args.key,args.kind)
    if args.preflight:
        prepare();initialize_worker(KEY,KIND)
        first=evaluate_pair(4100);again=evaluate_pair(4100,repeat=True)
        assert [stable_row(r) for r in first]==[stable_row(r) for r in again]
        checked=native_parity()
        write_json(OUT/'preflight.json',dict(passed=True,key=KEY,kind=KIND,seed=4100,steps=200,deterministic_repeat=True,
            native_training_inference_parity=checked,eight_metrics_present_and_finite=True,initial_state_reference_match=True,
            energy_resampling_forbidden=True,source_and_checkpoint_hash_checks=True,policy_weights_unchanged=True,primary_metrics=list(PRIMARY)))
        print('PREFLIGHT_PASSED '+KEY+' '+KIND,flush=True);return
    assert json.loads((OUT/'preflight.json').read_text())['passed']
    manifest=json.loads((OUT/'manifest.json').read_text());assert sha(__file__)==manifest['evaluator_sha256']
    assert not (OUT/'completed.json').exists() and not (OUT/'failed.json').exists()
    results={}
    with ProcessPoolExecutor(max_workers=PLAN['workers'],mp_context=multiprocessing.get_context('spawn'),initializer=initialize_worker,initargs=(KEY,KIND)) as pool:
        futures={pool.submit(evaluate_pair,s):s for s in PLAN['seeds']}
        for future in as_completed(futures):
            seed=futures[future];results[seed]=future.result()
            write_json(OUT/'progress.json',dict(updated_at=now(),scenes_completed=len(results),scenes_total=100))
    repeat=json.loads((OUT/'repeat/seed4100.json').read_text())
    assert [stable_row(r) for r in results[4100]]==[stable_row(r) for r in repeat]
    initialize_worker(KEY,KIND);finish(results)


if __name__=='__main__':
    try:main()
    except BaseException:
        if OUT and OUT.exists():write_json(OUT/'failed.json',dict(failed_at=now(),traceback=traceback.format_exc()))
        raise


