"""Audited comparison of all completed repaired-environment fixed100 tests."""
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import numpy as np

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'plan.json').read_text())
OUT=Path(PLAN['output'])
METRICS=(
    ('charge_success_rate','成功率','%','Success rate (%)'),
    ('total_ev_charging_net_profit','FCS+MCS总净收益','元/场景','Total net profit (yuan/scene)'),
    ('avg_fcs_idle_time_min','FCS平均空闲时间','分钟/FCS','FCS idle time (min/FCS)'),
    ('avg_mcs_idle_time_min','MCS平均空闲时间','分钟/MCS','MCS idle time (min/MCS)'),
    ('avg_mcs_movement_cost','MCS平均移动损耗','元/MCS','MCS movement cost (yuan/MCS)'),
    ('avg_mcs_ev_charging_revenue','MCS平均充电销售收入','元/MCS','MCS charging sales (yuan/MCS)'),
    ('avg_ev_detour_distance_km','EV平均绕行距离','公里/已匹配EV','EV detour (km/matched EV)'),
    ('avg_ev_charging_delay_min','EV平均等待时间','分钟/已匹配或失败EV','EV waiting time (min/resolved EV)'),
)
EXTRA=('avg_mcs_movement_energy_kwh','avg_mcs_movement_distance_km',
    'avg_mcs_ev_charging_profit','avg_mcs_ev_charging_net_profit','legacy_avg_ev_detour_distance_km')
FIELDS=[m[0] for m in METRICS]+list(EXTRA)
SEEDS=list(range(4100,4200))


def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvwrite(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
def scale(k):return 100 if k=='charge_success_rate' else 1


def load_source(source,reference=None,reference_manifest=None):
    directory=Path(source['directory'])
    done=json.loads((directory/'completed.json').read_text())
    manifest=json.loads((directory/'manifest.json').read_text())
    assert done.get('scenarios',done.get('scenarios_per_policy'))==100
    for name,digest in done['files_sha256'].items():assert sha(directory/name)==digest,(directory,name)
    assert manifest['seeds']==SEEDS and manifest['horizon']==200
    assert manifest['device']=='cpu' and manifest['greedy']
    assert manifest['counts']==dict(ev=300,mcs=10,fcs=5)
    assert manifest['matching_formula_unchanged'] and manifest['new_training_sources_equal_current']
    assert [r['field'] for r in manifest['primary_metrics']]==[m[0] for m in METRICS]
    policy=manifest['policies'][source['policy']]
    assert policy['episode']==source['episode']
    assert sha(policy['checkpoint'])==policy['checkpoint_sha256']
    assert sha(manifest['dataset']['path'])==manifest['dataset']['sha256']
    if reference_manifest is not None:
        assert manifest['dataset']==reference_manifest['dataset']
        assert manifest['electric_distribution']['mean']==reference_manifest['electric_distribution']['mean']==40
        assert manifest['electric_distribution']['std']==reference_manifest['electric_distribution']['std']==16
        common={p:h for p,h in manifest['current_source_sha256'].items()
                if p.startswith('demo/') or p.startswith('experiments/local_outcome_v1/') or p.endswith('self_feature/evaluation/metrics.py')}
        assert all(reference_manifest['current_source_sha256'][p]==h for p,h in common.items())
    with (directory/'scenarios.csv').open() as stream:
        rows=[r for r in csv.DictReader(stream) if r['policy']==source['policy']]
    assert [int(r['seed']) for r in rows]==SEEDS and len(rows)==100
    for index,row in enumerate(rows):
        assert (int(row['steps']),int(row['num_ev']),int(row['num_mcs']),int(row['num_fcs']),int(row['checkpoint_episode']))==(200,300,10,5,source['episode'])
        assert all(float(row[k])==0 for k in ('initial_track_mismatch_count','second_ev_sample_count','max_matching_track_gap_km','max_detour_difference_km'))
        assert all(math.isfinite(float(row[k])) for k in FIELDS)
        assert float(row['avg_ev_detour_distance_km'])==float(row['legacy_avg_ev_detour_distance_km'])
        assert math.isclose(float(row['charge_success_rate']),float(row['success_count'])/(float(row['success_count'])+float(row['failure_count'])),abs_tol=1e-12)
        assert math.isclose(float(row['total_ev_charging_net_profit']),float(row['mcs_ev_charging_profit'])+float(row['fcs_ev_charging_profit'])-float(row['mcs_nonservice_movement_cost']),abs_tol=1e-7)
        assert math.isclose(float(row['avg_mcs_movement_cost']),float(row['mcs_cost'])/10,abs_tol=1e-9)
        assert math.isclose(float(row['avg_mcs_ev_charging_revenue']),float(row['mcs_ev_charging_revenue'])/10,abs_tol=1e-9)
        if reference is not None:
            for key in ('initial_world_sha256','constructor_sha256','initial_energy_mean_kwh','initial_energy_std_kwh','initial_success_count','initial_failure_count'):
                assert row[key]==reference[index][key],(source['key'],row['seed'],key)
    saved=json.loads((directory/'summary.json').read_text())
    if isinstance(saved,list):saved=next(r for r in saved if r['policy']==source['policy'])
    result=dict(model=source['model'],model_key=source['model_key'],kind=source['kind'],episode=source['episode'],
        scenarios=100,source_key=source['key'],inference_result_reused=False)
    for key in FIELDS:
        values=np.array([float(r[key]) for r in rows])
        result[key]=float(values.mean());result[key+'_std_across_scenarios']=float(values.std())
        assert math.isclose(saved[key],result[key],rel_tol=0,abs_tol=1e-8)
    names=('manifest.json','completed.json','preflight.json','summary.csv','summary.json','scenarios.csv','REPORT.md')
    provenance=dict(**source,checkpoint=policy['checkpoint'],checkpoint_sha256=policy['checkpoint_sha256'],
        input_files_sha256={n:sha(directory/n) for n in names})
    return rows,result,manifest,provenance


def verify_xor_alias(source):
    import torch
    torch.set_num_threads(1)
    best=Path(source['checkpoint']);latest=Path(PLAN['xorsgat_latest_checkpoint'])
    a=torch.load(best,map_location='cpu',weights_only=False);b=torch.load(latest,map_location='cpu',weights_only=False)
    assert a['model']==b['model']=='xor_attention_candidate_cross_channel'
    assert a['metadata']['episode']==b['metadata']['episode']==1500
    assert a['metadata']['config']==b['metadata']['config'] and a['metadata']['source_sha256']==b['metadata']['source_sha256']
    assert a['actor'].keys()==b['actor'].keys()
    assert all(torch.equal(a['actor'][k],b['actor'][k]) for k in a['actor'])
    return dict(model_key='xorsgat',kind='latest',episode=1500,evaluation_source='xorsgat_best',
        reason='Best1500 and Latest1500 Actor weights are exactly equal; deterministic Actor-only CPU inference results reused',
        actor_state_tensors_exactly_equal=True,best_checkpoint=str(best),best_checkpoint_sha256=sha(best),
        latest_checkpoint=str(latest),latest_checkpoint_sha256=sha(latest),additional_test_scenarios=0)


def table(lines,rows):
    lines+=['','| 模型 | Checkpoint | '+' | '.join(m[1]+' / '+m[2] for m in METRICS)+' |',
        '| --- | --- | '+' | '.join(['---:']*8)+' |']
    for row in rows:
        values=[f"{row[k]*scale(k):.4f}" for k,_,_,_ in METRICS]
        lines.append('| '+row['model']+' | '+row['kind']+str(row['episode'])+('†' if row['inference_result_reused'] else '')+' | '+' | '.join(values)+' |')


def main():
    groups={};summaries={};manifests={};provenance=[]
    for source in PLAN['sources']:
        ref=groups.get(PLAN['reference']);refmanifest=manifests.get(PLAN['reference'])
        rows,summary,manifest,record=load_source(source,ref,refmanifest)
        groups[source['key']]=rows;summaries[source['key']]=summary;manifests[source['key']]=manifest;provenance.append(record)
    assert len(groups)==13 and len(PLAN['model_order'])==7
    alias=verify_xor_alias(provenance[0])
    xor_latest=dict(summaries['xorsgat_best'],kind='latest',inference_result_reused=True)
    views={kind:[xor_latest if model=='xorsgat' and kind=='latest' else summaries[model+'_'+kind]
                 for model in PLAN['model_order']] for kind in ('best','latest')}
    views['registry_kind']=[summaries[model+'_'+PLAN['registry_kind'][model]] for model in PLAN['model_order']]
    OUT.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,OUT/'compare.py');shutil.copy2(HERE/'plan.json',OUT/'plan.json')
    registry=json.loads(Path(PLAN['registry']).read_text())
    write(OUT/'historical_registry_snapshot.json',registry)
    for source in provenance:
        dest=OUT/'sources'/source['key'];dest.mkdir(parents=True)
        for name in source['input_files_sha256']:shutil.copy2(Path(source['directory'])/name,dest/name)
        csvwrite(dest/'selected_scenarios.csv',groups[source['key']])
    csvwrite(OUT/'all_checkpoints_summary.csv',list(summaries.values()));write(OUT/'all_checkpoints_summary.json',list(summaries.values()))
    combined=[]
    for key,rows in groups.items():
        summary=summaries[key]
        combined.extend(dict(model=summary['model'],source_key=key,kind=summary['kind'],**row) for row in rows)
    csvwrite(OUT/'all_scenarios.csv',combined)
    for name,rows in views.items():csvwrite(OUT/(name+'_summary.csv'),rows);write(OUT/(name+'_summary.json'),rows)
    csvwrite(OUT/'best_latest_summary.csv',views['best']+views['latest'])
    samples=np.random.default_rng(12403).integers(0,100,size=(10000,100));differences=[]
    ref=groups[PLAN['reference']]
    for key,rows in groups.items():
        for metric,_,_,_ in METRICS:
            delta=np.array([float(a[metric])-float(b[metric]) for a,b in zip(rows,ref)])
            low,high=np.quantile(delta[samples].mean(1),[.025,.975])
            differences.append(dict(model=summaries[key]['model'],kind=summaries[key]['kind'],episode=summaries[key]['episode'],
                source_key=key,reference='XORSGAT Best1500',metric=metric,difference=float(delta.mean()),
                relative_percent=float(delta.mean()/summaries[PLAN['reference']][metric]*100),ci95_low=float(low),ci95_high=float(high)))
    csvwrite(OUT/'paired_vs_xorsgat.csv',differences)
    latest_best=[]
    for model in PLAN['model_order']:
        best=groups[model+'_best'];latest=best if model=='xorsgat' else groups[model+'_latest']
        for metric,_,_,_ in METRICS:
            delta=np.array([float(a[metric])-float(b[metric]) for a,b in zip(latest,best)])
            low,high=np.quantile(delta[samples].mean(1),[.025,.975])
            latest_best.append(dict(model=model,contrast='latest-best',metric=metric,difference=float(delta.mean()),
                ci95_low=float(low),ci95_high=float(high),identical_actor_reuse=model=='xorsgat'))
    csvwrite(OUT/'latest_minus_best.csv',latest_best)
    coverage=dict(learned_models=7,unique_completed_evaluation_groups=13,unique_model_scene_rows=1300,
        best_view_rows=7,latest_view_rows=7,registry_kind_view_rows=7,sgat='Supplementary trained comparison; not in original checkpoint registry',
        excluded=PLAN['exclusions'],checkpoint_selection='Best uses training validation selection; Latest fixed episode1500; registry-kind preserves original best/latest type; no test-score-based selection')
    write(OUT/'coverage.json',coverage);write(OUT/'aliases.json',[alias])
    write(OUT/'provenance.json',dict(created_at=now(),sources=provenance,all100_initial_states_paired=True,
        physical_and_metric_sources_equal=True,bootstrap_resamples=10000,bootstrap_seed=12403,seeds=SEEDS))
    plot(views,groups,samples)
    lines=['# 修复环境：全部已测学习模型固定100场对比','',
        '7款模型，13组已完成的独立checkpoint评测，每组100场；共1300条模型-场景记录。',
        '全部使用修复后环境重训练权重；seed4100–4199，每场200步，300EV、10MCS、5FCS，电量采样均值40/标准差16，CPU greedy。',
        '逐场核验场景初值、轨迹、首次电量、物理与指标源码、CSV/摘要及权重指纹；全部8项指标完整，绕行新旧口径完全一致。','',
        '## 沿用原清单checkpoint类型的主对比','',
        '原清单使用XORSGAT Best、GAT-MAPPO Latest、NodeOnly Latest、MFCSCN Best、SA-MADRL-M Latest、GAT-D3QN Latest；本表保持这些类型，权重均换为修复后重训练结果。',
        '乘法SGAT作为新增对照列入，使用验证集选定Best240。未按固定测试集结果选择表现更高的checkpoint。']
    table(lines,views['registry_kind'])
    lines+=['','## 全部Best：训练验证集选定']
    table(lines,views['best'])
    lines+=['','## 全部Latest：统一训练1500轮']
    table(lines,views['latest'])
    lines+=['','† XORSGAT Best1500与Latest1500的Actor各张量逐元素完全相同；相同CPU确定性Actor推理复用已有100场结果，没有额外重复评测。详见aliases.json。',
        'Best来自训练验证集选择，在固定测试集不一定高于Latest。Best与Latest结果全部保留，不能按测试集逐模型挑选较高成绩当作统一模型选择规则。','',
        '## 主要配对差值','',
        '差值均为该模型−XORSGAT Best1500；成功率单位为百分点，其余为原指标单位。10000次配对bootstrap，seed12403。','',
        '| 模型 | Checkpoint | 成功率差 [95%区间] / 百分点 | 净收益差 [95%区间] / 元 |','| --- | --- | ---: | ---: |']
    for row in views['registry_kind']:
        values=[]
        for metric in ('charge_success_rate','total_ev_charging_net_profit'):
            d=next(d for d in differences if d['source_key']==row['source_key'] and d['metric']==metric);f=scale(metric)
            values.append(f"{d['difference']*f:+.4f} [{d['ci95_low']*f:+.4f}, {d['ci95_high']*f:+.4f}]")
        lines.append('| '+row['model']+' | '+row['kind']+str(row['episode'])+' | '+' | '.join(values)+' |')
    lines+=['','## 统计口径与覆盖范围','',
        '成功率为逐场匹配成功/(匹配成功+失败)后等权平均，未决EV不算失败；总净收益为MCS与FCS对EV订单利润减MCS非服务移动成本。',
        '空闲时间为单台FCS/MCS场景累计分钟；移动损耗为全部实际移动能耗×购电单价/MCS数量，不从净收益重复扣减。充电收益为MCS对EV销售收入/MCS数量，另外保存订单利润和净利润。',
        'EV绕行按已匹配EV平均；等待按已匹配/失败EV平均，不含行驶和充电。全部指标逐场计算后等权平均100场，标准差为场景总体标准差。',
        'Static与Greedy-gap历史固定100场的seed4100初值哈希与本轮修复环境不同，未纳入本表；需要同环境重新评测才能合并。原历史checkpoint清单及旧结果保持原样。',
        '区间仅反映这100个场景的差异，不含多次训练种子差异。此固定集曾反复用于模型比较，并非新盲测集；不与修复前历史85.0187%混用。','',
        '## 文件','',
        'registry_kind_summary.csv/json：主表；best_summary.csv/json与latest_summary.csv/json：统一checkpoint规则的两张完整8指标表；all_checkpoints_summary.csv/json：13组独立评测。',
        'all_scenarios.csv：1300条逐场记录；paired_vs_xorsgat.csv：8指标配对差值与95%区间；latest_minus_best.csv：每模型Latest−Best差值。',
        'best_latest_metrics.png/pdf：7模型Best/Latest的8项指标图；registry_kind_paired_differences.png/pdf：主表对XORSGAT的配对差值图。',
        'sources/：各组输入结果副本、原始manifest/完成标记和筛选后的100条CSV。XORSGAT原测试目录另含旧权重结果，主表仅使用new_best1500，筛选记录见selected_scenarios.csv。',
        'provenance.json：全部来源与校验和；aliases.json：XORSGAT相同Actor权重复用证明；coverage.json：覆盖与缺失。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    for source in provenance:
        assert all(sha(Path(source['directory'])/n)==h for n,h in source['input_files_sha256'].items())
    files=[p for p in OUT.iterdir() if p.is_file()]
    write(OUT/'completed.json',dict(completed_at=now(),models=7,independent_checkpoint_evaluations=13,model_scene_rows=1300,
        all100_initial_states_paired=True,source_inputs_unchanged=True,files_sha256={p.name:sha(p) for p in files}))
    print('COMPLETE '+str(OUT),flush=True)
    print(json.dumps(views['registry_kind'],ensure_ascii=False,indent=2))


def plot(views,groups,samples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=[r['model'] for r in views['best']]
    fig,axes=plt.subplots(4,2,figsize=(16,18),layout='constrained')
    for axis,(metric,_,_,title) in zip(axes.flat,METRICS):
        for kind,color,offset in [('best','#2f6ca8',-.12),('latest','#d48027',.12)]:
            for i,row in enumerate(views[kind]):
                a=np.array([float(r[metric]) for r in groups[row['source_key']]])*scale(metric)
                mean=a.mean();low,high=np.quantile(a[samples].mean(1),[.025,.975])
                axis.errorbar(mean,i+offset,xerr=[[mean-low],[high-mean]],fmt='o',color=color,capsize=3,markersize=5,
                    label=kind.capitalize() if i==0 else None)
        axis.set_yticks(range(7),labels);axis.invert_yaxis();axis.set_xlabel(title);axis.grid(axis='x',alpha=.2);axis.legend(loc='best',fontsize=8)
    fig.suptitle('Repaired environment: Best and Latest on the same 100 scenes\nMean with 95% scene-bootstrap interval; XORSGAT Latest reuses identical Best1500 Actor',fontsize=14)
    for suffix in ('png','pdf'):fig.savefig(OUT/('best_latest_metrics.'+suffix),dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(16,18),layout='constrained')
    ref=groups[PLAN['reference']]
    for axis,(metric,_,_,title) in zip(axes.flat,METRICS):
        for i,row in enumerate(views['registry_kind']):
            d=np.array([float(a[metric])-float(b[metric]) for a,b in zip(groups[row['source_key']],ref)])*scale(metric)
            mean=d.mean();low,high=np.quantile(d[samples].mean(1),[.025,.975])
            axis.errorbar(mean,i,xerr=[[max(mean-low,0.)],[max(high-mean,0.)]],fmt='o',capsize=3,markersize=5,color='#2f6ca8' if i==0 else '#63676d')
        axis.axvline(0,color='#a5392d',lw=1,linestyle='--')
        axis.set_yticks(range(7),[r['model']+' '+r['kind'].capitalize()+str(r['episode']) for r in views['registry_kind']]);axis.invert_yaxis()
        axis.set_xlabel('Difference: '+title.replace('Success rate (%)','Success rate (percentage points)'));axis.grid(axis='x',alpha=.2)
    fig.suptitle('Original registry checkpoint kinds after environment repair\nModel minus XORSGAT Best1500; paired 95% scene-bootstrap interval',fontsize=14)
    for suffix in ('png','pdf'):fig.savefig(OUT/('registry_kind_paired_differences.'+suffix),dpi=170)
    plt.close(fig)


if __name__=='__main__':main()
