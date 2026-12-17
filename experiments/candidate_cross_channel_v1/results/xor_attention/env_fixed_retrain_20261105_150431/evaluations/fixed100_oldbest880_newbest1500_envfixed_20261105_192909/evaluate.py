"""Paired Actor-only fixed100 evaluation in the corrected shared environment."""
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
ROOT, OUT = Path(PLAN['root']), Path(PLAN['output'])
sys.path.insert(0, str(ROOT))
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
    import torch
    from experiments.candidate_cross_channel_v1 import inference, runtime, train
    from core import EV, euclidean_distance
    from world import World
    from experiments.baselines.common.environment import initial_world_hash
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import MovementCost, business_metrics, DEFINITIONS
    from metrics_v15_xorsgcn import episode_business_metrics
    import config
    return locals()


def prepare():
    assert PLAN['seeds'] == list(range(4100,4200)) and PLAN['horizon'] == 200
    m = imports(); train=m['train']; config=m['config']
    current=train.source_hashes()
    old=json.loads(Path(PLAN['policies']['old_best880']['config']).read_text())
    new=json.loads(Path(PLAN['policies']['new_best1500']['config']).read_text())
    changed={p for p,h in old['source_sha256'].items() if current.get(p)!=h}
    assert changed == {'demo/world.py','demo/core.py','demo/environment.py',
                       'experiments/local_outcome_v1/lo_env.py','experiments/local_outcome_v1/test_local.py'}, changed
    assert current==new['source_sha256']
    assert old['aggregation']==new['aggregation']==train.AGGREGATION_CONFIG
    assert old['dataset']==new['dataset'] and sha(new['dataset']['path'])==new['dataset']['sha256']
    assert (config.NUM_EV,config.NUM_MCS,config.NUM_FCS)==(300,10,5)
    for info in PLAN['policies'].values():
        info['checkpoint_sha256']=sha(info['checkpoint'])
        if 'expected_sha256' in info: assert info['expected_sha256']==info['checkpoint_sha256']
    sources=dict(current)
    for module in list(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename:
            p=Path(filename).resolve()
            if p.suffix=='.py' and p.is_file() and p.is_relative_to(ROOT) and not p.is_relative_to(ROOT/'.venv'):
                sources[str(p.relative_to(ROOT))]=sha(p)
    definitions=dict(m['DEFINITIONS'],
        avg_mcs_movement_cost='actual movement energy * RC_PRICE / MCS count; service + reposition + recharge travel; do not deduct again from net profit',
        avg_mcs_ev_charging_revenue='EV charging sales revenue booked by MCS / MCS count; same definition as original comparison chart',
        avg_ev_detour_distance_km='at each successful match: [d(actual EV position,charger)+d(charger,next waypoint)-d(actual EV position,next waypoint)]/1000; average matched EVs within each scene',
        avg_mcs_movement_energy_kwh='sum actual movement_energy_kwh / MCS count',
        avg_mcs_movement_distance_km='sum actual movement_distance_km / MCS count',
        avg_mcs_ev_charging_profit='MCS EV order margin / MCS count',
        avg_mcs_ev_charging_net_profit='MCS EV order margin minus nonservice movement cost, divided by MCS count',
        legacy_avg_ev_detour_distance_km='unchanged physical matching legacy formula; verify equality to actual-position formula')
    manifest=dict(started_at=now(),protocol='fixed100_paired_repaired_environment_v1',
        policies=PLAN['policies'],seeds=PLAN['seeds'],horizon=200,counts=dict(ev=300,mcs=10,fcs=5),
        device='cpu',greedy=True,torch_threads_per_worker=1,workers=PLAN['workers'],
        inference='native candidate_cross_channel_v1.InferenceEngine + InferenceAgent',
        primary_metrics=[dict(field=k,label=l,unit=u) for k,l,u in zip(PRIMARY,LABELS,UNITS)],definitions=definitions,
        environment='both policies: same corrected demo.World; restore accepted first energy and own track[0]',
        electric_distribution=dict(mean=config.EV_POWER_MEAN,std=config.EV_POWER_STD,selection='sampled energy < track distance * POWER_UNIT; no second energy sample'),
        old_vs_current_source_changes=sorted(changed),new_training_sources_equal_current=True,
        current_source_sha256=sources,dataset=new['dataset'],matching_formula_unchanged=True,
        evaluator_sha256=sha(__file__),primary_mean='equal scene weights over100 seeds',
        paired_bootstrap=dict(resamples=10000,seed=12403,interval='percentile95% of mean(new-old) across paired scenes'),
        critic_module_constructed=False,optimizer_updates=False,formal_learning_reward=False,
        repeat_check_seed=4100,normalization='original trained four-neighbor counts and five Actor context fields',
        regression_reference=PLAN['regression_reference'])
    write_json(OUT/'manifest.json',manifest)
    for p in sources:
        dst=OUT/'source_snapshot'/p;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dst)
    shutil.copy2(__file__,OUT/'evaluate.py')
    shutil.copy2(HERE/'plan.json',OUT/'plan.json')
    return manifest


def initialize_worker():
    global M, POLICIES, MANIFEST
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    M=imports();torch=M['torch']
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest');torch.manual_seed(42)
    MANIFEST=json.loads((OUT/'manifest.json').read_text())
    for label,info in MANIFEST['policies'].items():
        assert sha(info['checkpoint'])==info['checkpoint_sha256']
        policy,meta=M['inference'].InferenceAgent.load(info['checkpoint'],'cpu')
        assert meta['episode']==info['episode']
        assert sum(p.numel() for p in policy.actor.parameters())==65221
        assert not policy.actor.training and not any(p.requires_grad for p in policy.actor.parameters())
        POLICIES[label]=(policy,actor_hash(policy.actor))
    os.chdir(ROOT/'demo')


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
            engine=M['inference'].InferenceEngine(seed,200)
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
        assert actor_hash(policy.actor)==weight_hash
        result.append(row);events_all.extend(events)
    a,b=result
    for k in ('initial_world_sha256','constructor_sha256','initial_energy_mean_kwh','initial_energy_std_kwh','initial_success_count','initial_failure_count'):
        assert a[k]==b[k],(seed,k,a[k],b[k])
    folder=OUT/('repeat' if repeat else 'scenes')
    folder.mkdir(exist_ok=True)
    write_json(folder/f'seed{seed}.json',result)
    write_csv(folder/f'seed{seed}_matches.csv',events_all)
    return result


def stable_row(row):
    return {k:v for k,v in row.items() if k!='rollout_seconds'}


def finish(pairs):
    import numpy as np
    rows=[r for seed in PLAN['seeds'] for r in pairs[seed]]
    write_csv(OUT/'scenarios.csv',rows)
    metrics=[k for k,v in rows[0].items() if isinstance(v,(int,float)) and k not in ('seed','checkpoint_episode','steps','num_ev','num_mcs','num_fcs','rollout_seconds')]
    aggregate=[]
    for label in PLAN['policies']:
        group=[r for r in rows if r['policy']==label]
        summary=dict(policy=label,checkpoint_episode=group[0]['checkpoint_episode'],scenarios=100)
        for k in metrics:
            values=np.asarray([r[k] for r in group],dtype=float)
            if np.isfinite(values).any():
                summary[k]=float(np.nanmean(values));summary[k+'_std']=float(np.nanstd(values))
        aggregate.append(summary)
    write_csv(OUT/'summary.csv',aggregate);write_json(OUT/'summary.json',aggregate)
    rng=np.random.default_rng(12403);samples=rng.integers(0,100,size=(10000,100))
    comparison=[];differences=[]
    for seed in PLAN['seeds']:
        a,b=pairs[seed];differences.append(dict(seed=seed,**{k:b[k]-a[k] for k in PRIMARY+EXTRA}))
    for k in PRIMARY+EXTRA:
        a=np.asarray([pairs[s][0][k] for s in PLAN['seeds']]);b=np.asarray([pairs[s][1][k] for s in PLAN['seeds']]);d=b-a
        low,high=np.quantile(d[samples].mean(1),[.025,.975])
        comparison.append(dict(metric=k,old_mean=float(a.mean()),new_mean=float(b.mean()),difference=float(d.mean()),
            relative_percent=float(d.mean()/a.mean()*100),ci95_low=float(low),ci95_high=float(high),
            new_greater_scenes=int((d>1e-12).sum()),equal_scenes=int((abs(d)<=1e-12).sum()),new_lower_scenes=int((d < -1e-12).sum())))
    write_csv(OUT/'paired_differences.csv',differences);write_csv(OUT/'comparison.csv',comparison)
    with (OUT/'matching_events.csv').open('w',newline='') as dest:
        for index,seed in enumerate(PLAN['seeds']):
            with (OUT/'scenes'/f'seed{seed}_matches.csv').open() as src:
                header=next(src)
                if index==0:dest.write(header)
                shutil.copyfileobj(src,dest)
    manifest=json.loads((OUT/'manifest.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in manifest['current_source_sha256'].items())
    assert sha(manifest['dataset']['path'])==manifest['dataset']['sha256']
    assert all(sha(p['checkpoint'])==p['checkpoint_sha256'] for p in manifest['policies'].values())
    lines=['# 修复环境中的固定100场配对测试','',
           '旧Best880与新Best1500均使用同一修复后的环境；seed4100–4199，每场200步；CPU greedy，单线程/进程。',
           '每项指标先按场景计算，再等权平均100场。所有场景初值哈希、电量和轨迹均配对一致；每场检查无二次电量采样。',
           '', '| 指标 | 旧Best880 | 新Best1500 | 新−旧 | 单位 |', '| --- | ---: | ---: | ---: | --- |']
    for key,label,unit in zip(PRIMARY,LABELS,UNITS):
        c=next(c for c in comparison if c['metric']==key);scale=100 if key=='charge_success_rate' else 1
        lines.append(f"| {label} | {c['old_mean']*scale:.4f} | {c['new_mean']*scale:.4f} | {c['difference']*scale:+.4f} | {'%（差值为百分点）' if scale==100 else unit} |")
    lines+=['','MCS平均充电收益沿用此前对比图的充电销售收入口径；另存平均订单利润和运营净利润。',
            '移动损耗按实际移动能耗×购电单价/MCS数量，不会从总净收益重复扣除；同时保存平均kWh和公里。',
            '绕行距离按匹配时实际位置计算，同时保留旧口径及每笔匹配明细。EV等待时间按已匹配/失败EV的等待步数×5分钟统计，不含充电过程。',
            'summary.csv/json保存全部指标和场景标准差，comparison.csv保存配对均值差及95% bootstrap区间，scenarios.csv保存200条正式场景记录。',
            '区间反映场景抽样差异，不包含多次训练种子的差异。不能将旧历史环境85.02%的结果代替本次旧权重在修复环境下的结果。',
            'repeat/中seed4100为确定性复测，不计入100场平均；preflight.json记录启动前检查。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_json(OUT/'completed.json',dict(completed_at=now(),scenarios_per_policy=100,total_scenarios=200,steps=200,
        all_initial_states_paired=True,deterministic_repeat_passed=True,source_dataset_weights_unchanged=True,
        primary_metrics=list(PRIMARY),max_detour_difference_km=max(r['max_detour_difference_km'] for r in rows),
        files_sha256={n:sha(OUT/n) for n in ('manifest.json','scenarios.csv','summary.csv','comparison.csv','paired_differences.csv','matching_events.csv','REPORT.md')}))
    print('COMPLETE '+str(OUT),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if args.preflight:
        assert not (OUT/'manifest.json').exists()
        prepare();initialize_worker()
        first=evaluate_pair(4100);again=evaluate_pair(4100,repeat=True)
        assert [stable_row(r) for r in first]==[stable_row(r) for r in again]
        with Path(PLAN['regression_reference']).open() as f:
            ref=next(r for r in csv.DictReader(f) if int(r['seed'])==4100 and r['deterministic_repeat']=='False')
        assert first[0]['initial_world_sha256']==ref['initial_world_sha256']
        for k in M['business_metrics'].__globals__['METRICS']:
            assert math.isclose(float(first[0][k]),float(ref[k]),rel_tol=0,abs_tol=1e-8),(k,first[0][k],ref[k])
        assert math.isclose(first[0]['avg_ev_detour_distance_km'],float(ref['actual_position_avg_ev_detour_km']),abs_tol=1e-8)
        write_json(OUT/'preflight.json',dict(passed=True,seed=4100,steps=200,deterministic_repeat=True,previous_old_checkpoint_probe_metrics_reproduced=True,
            eight_metrics_present_and_finite=True,initial_state_pairing=True,energy_resampling_forbidden=True,
            source_and_checkpoint_hash_checks=True,actor_weights_unchanged=True,primary_metrics=list(PRIMARY)))
        print('PREFLIGHT_PASSED '+str(OUT),flush=True);return
    assert json.loads((OUT/'preflight.json').read_text())['passed']
    manifest=json.loads((OUT/'manifest.json').read_text())
    assert sha(__file__)==manifest['evaluator_sha256']
    assert not (OUT/'completed.json').exists()
    pairs={}
    with ProcessPoolExecutor(max_workers=PLAN['workers'],mp_context=multiprocessing.get_context('spawn'),initializer=initialize_worker) as pool:
        futures={pool.submit(evaluate_pair,s):s for s in PLAN['seeds']}
        for f in as_completed(futures):
            seed=futures[f];pairs[seed]=f.result()
            write_json(OUT/'progress.json',dict(updated_at=now(),paired_scenes_completed=len(pairs),paired_scenes_total=100))
    repeat=json.loads((OUT/'repeat/seed4100.json').read_text())
    assert [stable_row(r) for r in pairs[4100]]==[stable_row(r) for r in repeat]
    finish(pairs)


if __name__=='__main__':
    try:main()
    except BaseException:
        write_json(OUT/'failed.json',dict(failed_at=now(),traceback=traceback.format_exc()))
        raise
