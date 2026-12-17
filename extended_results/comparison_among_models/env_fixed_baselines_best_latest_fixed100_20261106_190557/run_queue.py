"""Eight checkpoints, one at a time, with four CPU scene workers per checkpoint."""
import csv
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import traceback
from common import HERE,ROOT,PLAN,ENV,tasks,command,verify_preflight,sha,write,now

STATE=dict(status='starting',created_at=now(),model_concurrency=1,device='cpu',workers_per_checkpoint=PLAN['workers'],current_model=None,current_kind=None,
    jobs=[dict(key=j['key'],model=j['label'],kind=kind,episode=j['checkpoints'][kind]['episode'],output=j['outputs'][kind],status='pending') for j,kind in tasks()])
PRIMARY=('charge_success_rate','total_ev_charging_net_profit','avg_fcs_idle_time_min','avg_mcs_idle_time_min',
    'avg_mcs_movement_cost','avg_mcs_ev_charging_revenue','avg_ev_detour_distance_km','avg_ev_charging_delay_min')
LABELS=('成功率/%','FCS+MCS总净收益/元','FCS平均空闲/分钟','MCS平均空闲/分钟','MCS平均移动损耗/元','MCS平均充电销售收入/元','EV平均绕行/公里','EV平均等待/分钟')
def publish():STATE['updated_at']=now();write(HERE/'status.json',STATE)
def csvwrite(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def combine():
    output=Path(PLAN['summary_output']);output.mkdir(parents=True,exist_ok=False)
    summaries=[];scenes=[];sources=[];paired=[]
    import numpy as np
    sample=np.random.default_rng(12403).integers(0,100,size=(10000,100))
    for job in PLAN['jobs']:
        groups={}
        for kind in PLAN['kinds']:
            p=Path(job['outputs'][kind]);done=json.loads((p/'completed.json').read_text())
            assert done['scenarios']==100
            assert all(sha(p/n)==h for n,h in done['files_sha256'].items())
            summary=json.loads((p/'summary.json').read_text())
            summaries.append({k:summary[k] for k in ('model','policy','checkpoint_kind','checkpoint_episode','scenarios',*PRIMARY,*[k+'_std_across_scenarios' for k in PRIMARY])})
            with (p/'scenarios.csv').open() as f:rows=list(csv.DictReader(f))
            assert [int(r['seed']) for r in rows]==PLAN['seeds']
            groups[kind]=rows
            scenes.extend(dict(model=job['label'],kind=kind,**{k:r[k] for k in ('seed','checkpoint_episode','steps','initial_world_sha256',*PRIMARY)}) for r in rows)
            dest=output/'sources'/job['key']/kind;dest.mkdir(parents=True)
            names=('manifest.json','completed.json','preflight.json','summary.csv','summary.json','scenarios.csv','REPORT.md')
            for name in names:shutil.copy2(p/name,dest/name)
            sources.append(dict(model=job['label'],kind=kind,output=str(p),sha256={n:sha(p/n) for n in names}))
        for a,b in zip(groups['latest'],groups['best']):assert a['initial_world_sha256']==b['initial_world_sha256']
        for k in PRIMARY:
            delta=np.array([float(a[k])-float(b[k]) for a,b in zip(groups['latest'],groups['best'])])
            low,high=np.quantile(delta[sample].mean(1),[.025,.975])
            paired.append(dict(model=job['label'],contrast='latest-best',metric=k,difference=float(delta.mean()),ci95_low=float(low),ci95_high=float(high)))
    csvwrite(output/'summary.csv',summaries);write(output/'summary.json',summaries);csvwrite(output/'scenarios.csv',scenes);csvwrite(output/'latest_minus_best.csv',paired)
    write(output/'provenance.json',sources);shutil.copy2(HERE/'plan.json',output/'plan.json');shutil.copy2(__file__,output/'run_queue.py')
    lines=['# 修复环境：四款基线Best / Latest固定100场测试','',
        '模型顺序：GAT-MAPPO、NodeOnly（4prior）、MFCSCN、SA-MADRL-M optimized；每款先Best再Latest。',
        '全部seed4100–4199，各200步，300EV、10MCS、5FCS；CPU greedy，checkpoint之间串行，单checkpoint内4个场景worker。',
        '每组预检查确认seed4100确定性、原生训练/推理200步观测动作物理状态一致、8项指标完整。',
        '全部场景初值与修复环境XORSGAT固定100场一致，无二次电量采样，绕行距离新旧口径一致。','',
        '| 模型 | Checkpoint | '+' | '.join(LABELS)+' |','| --- | --- | '+' | '.join(['---:']*8)+' |']
    for row in summaries:
        values=[row[k]*(100 if k=='charge_success_rate' else 1) for k in PRIMARY]
        lines.append('| '+row['model']+' | '+row['checkpoint_kind']+str(row['checkpoint_episode'])+' | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    lines+=['','指标逐场计算后等权平均100场，场景总体标准差见summary.csv。空闲时间按每FCS/MCS累计，移动损耗按每MCS实际移动能耗×电价，充电收益沿用销售收入口径。',
        'EV绕行对已匹配EV平均，等待对已匹配/失败EV平均，不含行驶和充电。净收益不重复扣减移动成本。',
        'latest_minus_best.csv为相同场景配对差值及95% bootstrap区间（10000次，seed12403）；CSV成功率以比例表示。区间仅反映场景差异，不含多次训练种子差异。',
        'sources/保留各组完整摘要、逐场CSV、预检查、manifest及完成标记；各组原目录还保留匹配明细、完整源码快照及MFCSCN预测误差。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    names=('summary.csv','summary.json','scenarios.csv','latest_minus_best.csv','provenance.json','REPORT.md')
    write(output/'completed.json',dict(completed_at=now(),checkpoints=8,scenarios_per_checkpoint=100,total_scenarios=800,files_sha256={n:sha(output/n) for n in names}))
    return str(output)


def main():
    assert json.loads((HERE/'preflight_completed.json').read_text())['passed']
    assert not (HERE/'status.json').exists()
    with (ROOT/'.env_fixed_fixed100_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);publish()
        for slot,(job,kind) in zip(STATE['jobs'],tasks()):
            try:
                output=verify_preflight(job,kind)
                assert not (output/'completed.json').exists()
                folder=HERE/'runs'/f"{job['key']}_{kind}";folder.mkdir(parents=True,exist_ok=False)
                cmd=command(job,kind)
                with (folder/'evaluation.log').open('w') as log:
                    child=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT)
                    slot.update(status='running',started_at=now(),pid=child.pid,log=str(folder/'evaluation.log'))
                    STATE.update(status='running',current_model=job['label'],current_kind=kind)
                    write(folder/'launch.json',dict(command=cmd,pid=child.pid,started_at=now()));publish();code=child.wait()
                assert code==0,f'Evaluation failed ({code}): {folder}'
                done=json.loads((output/'completed.json').read_text());assert done['scenarios']==100
                assert all(sha(output/n)==h for n,h in done['files_sha256'].items())
                slot.update(status='completed',completed_at=now());slot.pop('pid',None);publish()
            except Exception:
                slot.update(status='failed',failed_at=now(),error=traceback.format_exc());slot.pop('pid',None);publish()
                print(slot['error'],flush=True)
        if all(j['status']=='completed' for j in STATE['jobs']):STATE['summary_output']=combine()
        STATE.update(status='completed' if all(j['status']=='completed' for j in STATE['jobs']) else 'completed_with_failures',current_model=None,current_kind=None,finished_at=now());publish()
        write(HERE/'completed.json',STATE);print('QUEUE_FINISHED '+STATE['status'],flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        write(HERE/'queue_failed.json',dict(failed_at=now(),error=traceback.format_exc()));raise
