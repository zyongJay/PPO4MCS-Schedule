"""Detached four-run CUDA queue; wait only on this queue's own children."""
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import traceback
from common import HERE,ROOT,RESULTS,PLAN,ENV,command,config_for,verify_sources,write,now,sha

STATE=dict(status='starting',created_at=now(),concurrency=1,episodes_per_run=1500,wait_for_external_gpu_processes=False,
    current_entropy_coef=None,current_stage=None,jobs=[dict(key=j['key'],entropy_coef=j['entropy_coef'],actor_lr=j['config']['actor_lr'],critic_lr=j['config']['critic_lr'],output=j['output'],status='pending') for j in PLAN['jobs']])


def publish():
    STATE['updated_at']=now();write(HERE/'status.json',STATE);write(RESULTS/'status.json',STATE)


def verify_smoke(job,device):
    r=json.loads((HERE/'preflight'/f"{job['key']}_{device}.json").read_text())
    assert r['passed'] and r['entropy_coef']==job['entropy_coef'] and r['device']==device
    assert r['wrapper_sha256']==sha(HERE/'run_training.py') and r['common_sha256']==sha(HERE/'common.py')
    assert r['source_sha256']==PLAN['source_sha256']


def stage(job,slot,name,cmd):
    verify_sources()
    folder=HERE/'runs'/job['key'];folder.mkdir(parents=True,exist_ok=True)
    record=folder/(name+'.json');assert not record.exists()
    logfile=folder/(name+'.log')
    STATE.update(status='running',current_entropy_coef=job['entropy_coef'],current_stage=name)
    with logfile.open('w') as stream:
        child=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=stream,stderr=subprocess.STDOUT)
        info=dict(stage=name,entropy_coef=job['entropy_coef'],pid=child.pid,command=cmd,log=str(logfile),started_at=now())
        slot.update(status='running',stage=name,pid=child.pid,log=str(logfile));write(record,info);publish()
        code=child.wait()
    info.update(returncode=code,finished_at=now());write(record,info);slot.pop('pid',None);publish()
    return code


def resume_candidate(job):
    output=Path(job['output']);checkpoint=output/'checkpoints/latest_model.pt'
    if not checkpoint.exists() or (output/'completed.json').exists():return None
    import torch
    torch.set_num_threads(1)
    p=torch.load(checkpoint,map_location='cpu',weights_only=False);meta=p['metadata']
    if not (0<meta['episode']<1500 and meta['config']==job['config'] and meta['source_sha256']==PLAN['source_sha256']):return None
    try:
        with (output/'training_log.csv').open() as f:rows=list(csv.DictReader(f))
        with (output/'updates.csv').open() as f:updates=list(csv.DictReader(f))
    except FileNotFoundError:return None
    if [int(float(r['episode'])) for r in rows]!=list(range(1,meta['episode']+1)):return None
    if len(updates)!=meta['update_index'] or int(float(updates[-1]['episode']))!=meta['episode']:return None
    return dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),episode=meta['episode'],update_index=meta['update_index'],
        unchanged_config=True,replay_enforcement_unchanged=True,csv_checkpoint_boundary_verified=True)


def verify_complete(job):
    verify_sources();output=Path(job['output'])
    cfg=json.loads((output/'config.json').read_text());done=json.loads((output/'completed.json').read_text())
    assert done['episode']==1500 and done['updates']==188
    assert all(cfg[k]==v for k,v in job['config'].items())
    assert cfg['entropy_coef']==job['entropy_coef'] and cfg['actor_lr']==.0003 and cfg['critic_lr']==.0005 and cfg['device']=='cuda'
    assert cfg['source_sha256']==PLAN['source_sha256'] and cfg['aggregation']==PLAN['aggregation']
    with (output/'training_log.csv').open() as f:rows=list(csv.DictReader(f))
    assert [int(float(r['episode'])) for r in rows]==list(range(1,1501))
    with (output/'updates.csv').open() as f:updates=list(csv.DictReader(f))
    assert len(updates)==188
    assert all((output/'checkpoints'/n).is_file() for n in ('initial_model.pt','best_model.pt','latest_model.pt'))
    assert json.loads((output/'entropy_coef_experiment.json').read_text())['fresh_initialization_verified']
    result=dict(passed=True,verified_at=now(),episodes=1500,updates=188,entropy_coef=job['entropy_coef'],actor_lr=job['config']['actor_lr'],critic_lr=job['config']['critic_lr'],selection=done['selection'])
    write(HERE/'runs'/job['key']/'formal_verification.json',result)
    return result


def summarize():
    rows=[]
    for job,slot in zip(PLAN['jobs'],STATE['jobs']):
        row=dict(entropy_coef=job['entropy_coef'],actor_lr=job['config']['actor_lr'],critic_lr=job['config']['critic_lr'],status=slot['status'],episode=slot.get('verification',{}).get('episodes'),
            best_episode=None,best_validation_success_rate=None,best_validation_net_profit=None,output=job['output'])
        if slot['status']=='completed':
            s=slot['verification']['selection'];row.update(best_episode=s['selected_episode'],best_validation_success_rate=s['selected_success'],best_validation_net_profit=s['selected_profit'])
        rows.append(row)
    write(RESULTS/'training_summary.json',rows)
    with (RESULTS/'training_summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    preflight=json.loads((HERE/'preflight_completed.json').read_text());assert preflight['passed']
    assert preflight['wrapper_sha256']==sha(HERE/'run_training.py') and preflight['common_sha256']==sha(HERE/'common.py')
    assert not (HERE/'status.json').exists(),'Refuse duplicate queue'
    with (ROOT/'.entropy_coef_gpu_training_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(HERE/'queue_source.json',{n:sha(HERE/n) for n in ('run_queue.py','run_training.py','common.py','plan.json')})
        publish();summarize()
        for job,slot in zip(PLAN['jobs'],STATE['jobs']):
            try:
                verify_smoke(job,'cpu');assert not Path(job['output']).exists()
                code=stage(job,slot,'gpu_startup',command(job,smoke=True))
                assert code==0,'GPU startup failed; see '+slot['log']
                verify_smoke(job,'cuda');slot['gpu_startup_verified']=True
                code=stage(job,slot,'formal_training',command(job))
                if code:
                    candidate=resume_candidate(job)
                    if candidate:
                        slot['resume']=candidate;publish()
                        code=stage(job,slot,'resume_once_unchanged',command(job,resume=True))
                assert code==0,'Training failed; see '+slot['log']
                slot.update(status='completed',completed_at=now(),verification=verify_complete(job));slot.pop('stage',None);publish()
            except Exception:
                slot.update(status='failed',failed_at=now(),error=traceback.format_exc());slot.pop('pid',None)
                write(HERE/'runs'/job['key']/'failed.json',dict(failed_at=now(),error=slot['error']));publish()
                print(slot['error'],flush=True)
            summarize()
        STATE.update(status='completed' if all(s['status']=='completed' for s in STATE['jobs']) else 'completed_with_failures',
            current_entropy_coef=None,current_stage=None,finished_at=now());publish();summarize()
        write(HERE/'completed.json',STATE);write(RESULTS/'completed.json',STATE)
        print('ENTROPY_QUEUE_FINISHED '+STATE['status'],flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        write(HERE/'queue_failed.json',dict(failed_at=now(),error=traceback.format_exc()));raise
