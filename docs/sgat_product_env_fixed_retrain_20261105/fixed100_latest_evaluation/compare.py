"""Combine three completed repaired-environment fixed100 evaluations."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import numpy as np

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'plan.json').read_text())
OUT=Path(PLAN['comparison_output'])
METRICS=(
    ('charge_success_rate','成功率','%','Success rate (%)'),
    ('total_ev_charging_net_profit','FCS+MCS总净收益','元/场景','Total net profit (yuan/scene)'),
    ('avg_fcs_idle_time_min','FCS平均空闲时间','分钟/FCS','FCS idle time (min/FCS)'),
    ('avg_mcs_idle_time_min','MCS平均空闲时间','分钟/MCS','MCS idle time (min/MCS)'),
    ('avg_mcs_movement_cost','MCS平均移动损耗','元/MCS','MCS movement cost (yuan/MCS)'),
    ('avg_mcs_ev_charging_revenue','MCS平均充电收益（销售收入）','元/MCS','MCS charging sales (yuan/MCS)'),
    ('avg_ev_detour_distance_km','EV平均绕行距离','公里/已匹配EV','EV detour (km/matched EV)'),
    ('avg_ev_charging_delay_min','EV平均等待时间','分钟/已匹配或失败EV','EV waiting time (min/resolved EV)'),
)
EXTRA=('avg_mcs_movement_energy_kwh','avg_mcs_movement_distance_km',
       'avg_mcs_ev_charging_profit','avg_mcs_ev_charging_net_profit','legacy_avg_ev_detour_distance_km')


def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvwrite(p,rows):
    with Path(p).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    groups={};provenance=[];manifests=[]
    keys=[m[0] for m in METRICS]+list(EXTRA)
    for source in PLAN['comparison_sources']:
        directory=Path(source['directory'])
        done=json.loads((directory/'completed.json').read_text())
        assert done.get('scenarios',done.get('scenarios_per_policy'))==100
        manifest=json.loads((directory/'manifest.json').read_text());manifests.append(manifest)
        assert manifest['seeds']==list(range(4100,4200)) and manifest['horizon']==200
        assert manifest['device']=='cpu' and manifest['greedy']
        assert manifest['counts']==dict(ev=300,mcs=10,fcs=5)
        assert manifest['matching_formula_unchanged']
        assert manifest['dataset']==manifests[0]['dataset']
        assert [m['field'] for m in manifest['primary_metrics']]==[m[0] for m in METRICS]
        for p,h in done['files_sha256'].items():assert sha(directory/p)==h,(directory,p)
        physics={p:h for p,h in manifest['current_source_sha256'].items()
                 if p.startswith('demo/') or p.startswith('experiments/local_outcome_v1/') or p.endswith('self_feature/evaluation/metrics.py')}
        assert all(manifests[0]['current_source_sha256'][p]==h for p,h in physics.items())
        with (directory/'scenarios.csv').open() as stream:
            rows=[r for r in csv.DictReader(stream) if r['policy']==source['policy']]
        assert len(rows)==100 and [int(r['seed']) for r in rows]==list(range(4100,4200))
        for row in rows:
            assert (int(row['steps']),int(row['num_ev']),int(row['num_mcs']),int(row['num_fcs']))==(200,300,10,5)
            assert int(row['checkpoint_episode'])==source['episode']
            assert all(float(row[k])==0 for k in ('initial_track_mismatch_count','second_ev_sample_count','max_matching_track_gap_km','max_detour_difference_km'))
            assert all(np.isfinite(float(row[k])) for k in keys)
            assert abs(float(row['avg_ev_detour_distance_km'])-float(row['legacy_avg_ev_detour_distance_km']))<1e-10
        if groups:
            for row,ref in zip(rows,next(iter(groups.values()))):
                for field in ('initial_world_sha256','constructor_sha256','initial_energy_mean_kwh','initial_energy_std_kwh','initial_success_count','initial_failure_count'):
                    assert row[field]==ref[field],(source['key'],row['seed'],field)
        groups[source['key']]=rows
        provenance.append(dict(**source,files_sha256={n:sha(directory/n) for n in
            ('manifest.json','completed.json','scenarios.csv','summary.csv','summary.json','REPORT.md','preflight.json')}))
    OUT.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,OUT/'compare.py');shutil.copy2(HERE/'plan.json',OUT/'plan.json')
    for source in provenance:
        dest=OUT/'sources'/source['key'];dest.mkdir(parents=True)
        for name in source['files_sha256']:shutil.copy2(Path(source['directory'])/name,dest/name)
    summary=[];combined=[]
    for source in provenance:
        rows=groups[source['key']]
        entry=dict(model=source['label'],key=source['key'],checkpoint_episode=source['episode'],scenarios=100)
        for k in keys:
            values=np.array([float(r[k]) for r in rows])
            entry[k]=float(values.mean());entry[k+'_std_across_scenarios']=float(values.std())
        summary.append(entry)
        combined.extend(dict(model=source['label'],**r) for r in rows)
    csvwrite(OUT/'summary.csv',summary);write(OUT/'summary.json',summary)
    csvwrite(OUT/'scenarios.csv',combined)
    samples=np.random.default_rng(12403).integers(0,100,size=(10000,100))
    contrasts=[('sgat_best240','xorsgat_best1500'),('sgat_latest1500','xorsgat_best1500'),('sgat_latest1500','sgat_best240')]
    differences=[];paired=[]
    for a,b in contrasts:
        for ra,rb in zip(groups[a],groups[b]):
            paired.append(dict(contrast=a+' - '+b,seed=int(ra['seed']),**{k:float(ra[k])-float(rb[k]) for k in keys}))
        for k in keys:
            va=np.array([float(r[k]) for r in groups[a]]);vb=np.array([float(r[k]) for r in groups[b]])
            delta=va-vb;low,high=np.quantile(delta[samples].mean(1),[.025,.975])
            differences.append(dict(contrast=a+' - '+b,metric=k,left_mean=float(va.mean()),right_mean=float(vb.mean()),
                difference=float(delta.mean()),relative_percent=float(delta.mean()/vb.mean()*100),
                ci95_low=float(low),ci95_high=float(high),greater_scenes=int((delta>1e-12).sum()),
                equal_scenes=int((abs(delta)<=1e-12).sum()),lower_scenes=int((delta < -1e-12).sum())))
    csvwrite(OUT/'comparison.csv',differences);csvwrite(OUT/'paired_differences.csv',paired)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(13,13),layout='constrained')
    labels=[s['label'] for s in provenance];colors=['#2864aa','#d88a20','#2a9872']
    for axis,(k,_,unit,title) in zip(axes.flat,METRICS):
        for index,source in enumerate(provenance):
            values=np.array([float(r[k]) for r in groups[source['key']]])
            scale=100 if k=='charge_success_rate' else 1
            mean=values.mean()*scale;low,high=np.quantile(values[samples].mean(1),[.025,.975])*scale
            axis.errorbar(mean,index,xerr=[[mean-low],[high-mean]],fmt='o',color=colors[index],capsize=4,markersize=6)
        axis.set_yticks(range(3),labels);axis.invert_yaxis();axis.set_xlabel(title);axis.grid(axis='x',alpha=.2);axis.margins(y=.25)
    fig.suptitle('Repaired environment: 100 paired scenes (seeds 4100-4199)\nMean and 95% scene-bootstrap interval; one training seed',fontsize=14)
    for suffix in ('png','pdf'):fig.savefig(OUT/('metrics_comparison.'+suffix),dpi=180)
    plt.close(fig)
    lines=['# 修复环境固定100场：SGAT Best / Latest 与 XORSGAT','',
        '三组均使用修复环境重训练checkpoint；seed4100–4199，各200步，300EV、10MCS、5FCS；CPU greedy。',
        'XORSGAT复用此前修复环境Best1500测试，SGAT分别使用Best240与Latest1500。',
        '已逐场核验初值、轨迹、电量、物理/指标源码及数据一致；无二次电量采样，绕行距离新旧口径完全一致。','',
        '| 指标 | XORSGAT Best1500 | SGAT Best240 | SGAT Latest1500 | 单位 |','| --- | ---: | ---: | ---: | --- |']
    for k,label,unit,_ in METRICS:
        scale=100 if k=='charge_success_rate' else 1
        lines.append('| '+label+' | '+' | '.join(f'{r[k]*scale:.4f}' for r in summary)+' | '+unit+' |')
    lines+=['','## 配对差值及95%区间','',
        '每个差值先在相同seed内相减，再等权平均100场；10000次配对bootstrap，seed12403。成功率差值使用百分点。','',
        '| 对比（左减右） | 成功率差 / 百分点 [95%区间] | 净收益差 / 元 [95%区间] |','| --- | ---: | ---: |']
    for a,b in contrasts:
        subset=[d for d in differences if d['contrast']==a+' - '+b]
        values=[]
        for k,scale in (('charge_success_rate',100),('total_ev_charging_net_profit',1)):
            d=next(d for d in subset if d['metric']==k)
            values.append(f"{d['difference']*scale:+.4f} [{d['ci95_low']*scale:+.4f}, {d['ci95_high']*scale:+.4f}]")
        lines.append('| '+a+' − '+b+' | '+' | '.join(values)+' |')
    lines+=['','MCS充电收益为销售收入/辆MCS，另存订单利润及运营净利润；移动损耗为实际移动能耗×电价/MCS，不重复扣减净收益。',
        '每项指标逐场计算后等权平均；等待时间为匹配/失败前等待，绕行距离对已匹配EV计算。',
        '图中为各模型均值的场景bootstrap区间；判断差异请用comparison.csv中的配对差值区间。区间仅反映场景差异，不包含多次训练种子的变异。',
        '此固定集曾多次用于比较，并非新盲测集；不与修复前85.0187%的环境结果混用。',
        'sources/保存各组原始测试摘要、逐场CSV、manifest及完成标记；provenance.json记录来源和校验和。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write(OUT/'provenance.json',dict(created_at=now(),inputs=provenance,all100_initial_states_paired=True,
        environment_and_metric_sources_equal=True,seeds=list(range(4100,4200)),bootstrap_resamples=10000,bootstrap_seed=12403))
    for source in provenance:
        assert all(sha(Path(source['directory'])/n)==h for n,h in source['files_sha256'].items())
    files=('summary.csv','summary.json','scenarios.csv','comparison.csv','paired_differences.csv','metrics_comparison.png','metrics_comparison.pdf','REPORT.md','provenance.json')
    write(OUT/'completed.json',dict(completed_at=now(),models=3,scenarios_per_model=100,all_initial_states_paired=True,
        primary_metrics=[m[0] for m in METRICS],files_sha256={n:sha(OUT/n) for n in files}))
    write(Path(PLAN['output'])/'comparison_location.json',dict(output=str(OUT),report=str(OUT/'REPORT.md'),completed=True))
    print('COMPARISON_COMPLETE '+str(OUT),flush=True)


if __name__=='__main__':main()
