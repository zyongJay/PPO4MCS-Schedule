"""Detached CUDA evaluation with fail-fast CUDA probe, never silent CPU fallback."""
import json
import subprocess
import sys

sys.dont_write_bytecode = True
from experiment import HERE,ROOT,RUN
from protocol import now,write_json


def main():
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable: do not launch CPU substitutes')
    check = json.loads((RUN/'preflight_summary.json').read_text())
    if not check['passed']: raise RuntimeError('Preflight has not passed')
    workers = min(4,check['suggested_workers'])
    if (RUN/'launch.json').exists():
        old = json.loads((RUN/'launch.json').read_text())
        state = subprocess.check_output(['systemctl','--user','show',old['unit'],
            '--property=ActiveState','--value'],text=True).strip()
        if state in ('active','activating','reloading'): raise RuntimeError('Experiment already active')
    timestamp = now()
    unit = 'ppo-compare-gpu-mcs40-'+timestamp[:19].replace('-','').replace(':','').replace('T','-')
    command = ['systemd-run','--user','--unit='+unit,'--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(RUN/'suite.log'),'--property=StandardError=inherit',
        '--property=Nice=10','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
        '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
        '--setenv=PYTHONUNBUFFERED=1','--setenv=CUDA_VISIBLE_DEVICES=0',
        str(ROOT/'.venv/bin/python'),'-B','-u',str(HERE/'code/experiment.py'),'--workers',str(workers)]
    subprocess.run(command,cwd=ROOT,check=True)
    status = subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    record = dict(started_at=timestamp,unit=unit+'.service',status=status,command=command,
        workers=workers,new_scenarios=3200,device='cuda:0 for6 learned policies; cpu for2 rule policies',
        gpu_name=torch.cuda.get_device_name(0),automatic_monitor=False,old_results_preserved=True)
    write_json(RUN/'launch.json',record); print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
