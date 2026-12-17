"""One detached serial GPU queue; no training-metric monitoring loop."""
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from common import HERE,ROOT,PLAN,PYTHON,sha,write,command,now

STATE=dict(created_at=now(),status='starting',current_model=None,current_stage=None,
           concurrency=1,wait_for_external_gpu_processes=PLAN.get('wait_for_external_gpu_processes',True),
           jobs=[dict(key=j['key'],display_name=j['display_name'],order=j['order'],status='pending',output=j['output']) for j in PLAN['jobs']])
ENV=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
         PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(HERE/'matplotlib_gpu'))


def publish():
    STATE['updated_at']=now();write(HERE/'status.json',STATE)


def wait_gpu_idle(after_sgat=False):
    if not PLAN.get('wait_for_external_gpu_processes',True):return
    # Read GPU readiness solely to serialize scheduling; do not inspect losses
    # or episode metrics, and never signal/stop another process.
    last=None
    while True:
        if after_sgat:
            p=subprocess.run(['systemctl','--user','show',PLAN['after_unit'],'--property=ActiveState','--value'],text=True,capture_output=True)
            sgat=p.stdout.strip() in ('active','activating','deactivating')
        else:sgat=False
        p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],text=True,capture_output=True)
        if p.returncode:raise RuntimeError('Cannot verify GPU availability: '+p.stderr)
        processes=[line.strip() for line in p.stdout.splitlines() if line.split(',',1)[0].strip().isdigit()]
        if not sgat and not processes:return
        reason=dict(after_sgat=sgat,gpu_processes=processes)
        if reason!=last:
            STATE['status']='waiting_for_gpu';STATE['waiting_for']=reason;publish();last=reason
        time.sleep(30)


def verify_sources(job):
    a=json.loads((HERE/'audits'/f"{job['key']}.json").read_text())
    assert all(sha(ROOT/p)==h for p,h in a['source_sha256'].items()),'Source changed after startup check'
    assert sha(a['dataset']['path'])==a['dataset']['sha256'],'Dataset changed'
    assert all(sha(p)==h for p,h in a['historical_files_sha256'].items()),'Historical files changed'
    return a


def resume_sgat_once():
    output=Path(PLAN['after_output'])
    if (output/'completed.json').exists():return
    checkpoint=output/'checkpoints/latest_model.pt'
    if not checkpoint.exists():
        STATE['sgat_resume']=dict(status='unavailable',reason='No valid checkpoint');publish();return
    # The checkpoint and native entry enforce the original source/config and
    # replay checks. No tolerance change or optimizer-state substitution.
    audit=json.loads((ROOT/'docs/sgat_product_env_fixed_retrain_20261105/audit.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in audit['source_sha256'].items())
    cmd=[PYTHON,'-B','-u','-m','experiments.candidate_cross_channel_v1.product_attention.train',
         '--device','cuda','--episodes','1500','--output-dir',str(output),'--resume',str(checkpoint)]
    STATE.update(status='running',current_model='SGAT product',current_stage='resume_unchanged')
    STATE.pop('waiting_for',None)
    folder=HERE/'runs/sgat_resume';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'resume.log').open('w') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT)
        info=dict(status='running',started_at=now(),pid=child.pid,command=cmd,replay_thresholds_unchanged=True)
        STATE['sgat_resume']=info;publish();code=child.wait()
    info.update(status='completed' if code==0 and (output/'completed.json').exists() else 'failed',
                returncode=code,finished_at=now())
    info.pop('pid',None);write(folder/'result.json',info);publish()


def run_stage(job,stage,cmd):
    slot=STATE['jobs'][job['order']-1]
    STATE.update(status='running',current_model=job['display_name'],current_stage=stage)
    STATE.pop('waiting_for',None);slot.update(status='running',stage=stage)
    folder=HERE/'runs'/job['key'];folder.mkdir(parents=True,exist_ok=True)
    logfile=folder/(stage+'.log');record=folder/(stage+'.json')
    if record.exists():raise RuntimeError('Refusing to repeat stage '+str(record))
    with logfile.open('w') as stream:
        process=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=stream,stderr=subprocess.STDOUT)
        info=dict(stage=stage,model=job['display_name'],started_at=now(),pid=process.pid,command=cmd,log=str(logfile))
        write(record,info);slot.update(pid=process.pid,log=str(logfile));publish()
        code=process.wait()
    info.update(returncode=code,finished_at=now());write(record,info)
    slot.pop('pid',None);publish()
    if code:raise RuntimeError(f"{job['display_name']} stage {stage} failed ({code}); {logfile}")


def verify_completion(job):
    a=verify_sources(job);p=Path(job['output'])
    done=json.loads((p/'completed.json').read_text());cfg=json.loads((p/'config.json').read_text())
    assert done['episode']==job['target_episodes']==1500
    assert all(cfg[k]==v for k,v in a['config'].items())
    assert cfg['source_sha256']==a['source_sha256'] and cfg['device']=='cuda'
    with (p/'training_log.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==1500 and [int(float(r['episode'])) for r in rows]==list(range(1,1501))
    assert all((p/'checkpoints'/n).is_file() for n in ('initial_model.pt','best_model.pt','latest_model.pt'))
    result=dict(passed=True,verified_at=now(),episode=1500,output=str(p),selection=done.get('selection'),historical_files_preserved=True)
    write(HERE/'runs'/job['key']/'formal_completion.json',result)
    return result


def main():
    assert json.loads((HERE/'cpu_preflight_completed.json').read_text())['passed']
    assert not (HERE/'status.json').exists(),'Queue already started'
    with (ROOT/'.env_fixed_gpu_training_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(HERE/'queue_source.json',dict(run_queue_sha256=sha(__file__),common_sha256=sha(HERE/'common.py'),startup_check_sha256=sha(HERE/'startup_check.py')))
        STATE['started_at']=now();publish()
        wait_gpu_idle(after_sgat=True)
        if PLAN.get('resume_sgat_before_baselines',True):
            resume_sgat_once()
        else:
            STATE['sgat_resume']=dict(status='skipped',reason='User requested immediate GAT-MAPPO start')
            publish()
        STATE['sgat_finished_before_queue']=Path(PLAN['after_output'],'completed.json').exists()
        for job in PLAN['jobs']:
            slot=STATE['jobs'][job['order']-1]
            try:
                verify_sources(job)
                assert not Path(job['output']).exists(), 'Formal output already exists'
                predictor=None
                if job['key']=='mfcscn':
                    base=Path(job['output_root'])
                    oldmeta=json.loads((Path(job['baseline']['source_config']).parent/'forecaster/metadata.json').read_text())
                    seeds=oldmeta['all_data_seeds'];assert seeds==list(range(42,1542))
                    collect=[PYTHON,'-B','-u','-m','experiments.baselines.mfcscn.forecasting.collect',
                             '--output-dir',str(base/'forecast_data'),'--seed-start','42','--scenario-count','1500','--max-steps','200']
                    if (base/'forecast_data/manifest.json').exists():collect+=['--resume']
                    run_stage(job,'forecast_data_verify_or_collect',collect)
                    if not (base/'forecaster/completed.json').exists():
                        run_stage(job,'forecast_fit',[PYTHON,'-B','-u','-m','experiments.baselines.mfcscn.forecasting.fit',
                                  '--data-dir',str(base/'forecast_data'),'--output-dir',str(base/'forecaster'),'--threads','1'])
                    predictor=base/'forecaster'
                    meta=json.loads((predictor/'metadata.json').read_text())
                    assert meta['data_manifest_sha256']==sha(base/'forecast_data/manifest.json')
                    assert meta['model_sha256']==sha(predictor/'lightgbm.txt')
                    assert meta['parameters']==oldmeta['parameters'] and meta['all_data_seeds']==seeds and meta['requested_boost_rounds']==100
                    assert not set(meta['all_data_seeds']).intersection(range(4000,4200))
                wait_gpu_idle()
                smoke=[PYTHON,'-B','-u',str(HERE/'startup_check.py'),'--key',job['key'],'--device','cuda']
                if predictor:smoke+=['--forecaster',str(predictor)]
                if job['key'] in PLAN.get('reuse_gpu_startup_keys',[]):
                    report=HERE/'preflight'/f"{job['key']}_cuda.json"
                    prior=json.loads(report.read_text())
                    smoke_output=Path(prior['output'])
                    assert prior['passed'] and prior['device']=='cuda' and prior['key']==job['key']
                    assert smoke_output==Path(job['gpu_output'])
                    assert json.loads((smoke_output/'config.json').read_text())['source_sha256']==verify_sources(job)['source_sha256']
                    assert json.loads((smoke_output/'completed.json').read_text())['episode']==2
                    write(HERE/'runs'/job['key']/'gpu_startup_check_reused.json',dict(verified_at=now(),report=str(report),report_sha256=sha(report),passed=True,smoke_weights_reused=False))
                else:
                    run_stage(job,'gpu_startup_check',smoke)
                assert json.loads((HERE/'preflight'/f"{job['key']}_cuda.json").read_text())['passed']
                slot['gpu_startup_verified']=True
                wait_gpu_idle();verify_sources(job)
                run_stage(job,'formal_training',command(job,forecaster=predictor))
                slot.update(status='completed',completed_at=now(),verification=verify_completion(job));slot.pop('stage',None);publish()
            except Exception:
                error=traceback.format_exc()
                slot.update(status='failed',failed_at=now(),error=error);slot.pop('pid',None)
                write(HERE/'runs'/job['key']/'failed.json',dict(failed_at=now(),error=error));publish()
                print(error,flush=True)
                # Continue in sequence once the failed child has released GPU.
        STATE.update(status='completed' if all(j['status']=='completed' for j in STATE['jobs']) else 'completed_with_failures',current_model=None,current_stage=None,finished_at=now());publish()
        write(HERE/'completed.json',STATE)
        print('QUEUE_FINISHED '+STATE['status'],flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        write(HERE/'queue_failed.json',dict(failed_at=now(),error=traceback.format_exc()))
        raise
