"""Detached CPU evaluation queue, with no live metric monitoring."""
import json
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
from common import HERE,ROOT,PLAN,PYTHON,tasks,verify_preflight,write,now


def main():
    assert json.loads((HERE/'preflight_completed.json').read_text())['passed']
    assert not (HERE/'launch.json').exists()
    for job,kind in tasks():
        output=verify_preflight(job,kind);assert not (output/'completed.json').exists()
    unit='ppo-gat-d3qn-original-envfixed-fixed100-'+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S')
    cmd=['systemd-run','--user','--unit='+unit,'--property=Type=exec','--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(HERE/'queue.stdout.log'),'--property=StandardError=inherit',
        '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=PYTHONUNBUFFERED=1','--setenv=PYTHONDONTWRITEBYTECODE=1',PYTHON,'-B','-u',str(HERE/'run_queue.py')]
    subprocess.run(cmd,cwd=ROOT,check=True)
    raw=subprocess.check_output(['systemctl','--user','show',unit+'.service','--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    state=dict(line.split('=',1) for line in raw.splitlines() if '=' in line)
    record=dict(started_at=now(),unit=unit+'.service',command=cmd,startup_state=state,device='cpu',model_concurrency=1,
        workers_per_checkpoint=PLAN['workers'],checkpoint_order=[j['label']+' '+kind for j,kind in tasks()],
        checkpoints=2,scenes_per_checkpoint=100,total_scenarios=200,steps_per_scene=200,summary_output=PLAN['summary_output'],live_monitoring=False)
    write(HERE/'launch.json',record);assert state['ActiveState']=='active' and int(state['MainPID'])>0
    print(json.dumps({k:v for k,v in record.items() if k!='command'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
