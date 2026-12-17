"""Launch only the additional Greedy-gap evaluation."""
import json
import subprocess
import sys

sys.dont_write_bytecode = True
from run import HERE, ROOT, RUN
from protocol import now, write_json


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'launch.json').exists():
        previous = json.loads((RUN/'launch.json').read_text())
        state = subprocess.check_output(['systemctl','--user','show',previous['unit'],
            '--property=ActiveState','--value'],text=True).strip()
        if state in ('active','activating','reloading'): raise RuntimeError('Greedy supplement already active')
    timestamp = now()
    unit = 'ppo-greedy-ev700-mcs40-'+timestamp[:19].replace('-','').replace(':','').replace('T','-')
    command = ['systemd-run','--user','--unit='+unit,'--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(RUN/'suite.log'),'--property=StandardError=inherit',
        '--property=Nice=10','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
        '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=PYTHONUNBUFFERED=1',
        str(ROOT/'.venv/bin/python'),'-B','-u',str(HERE/'greedy_supplement/run.py')]
    subprocess.run(command,cwd=ROOT,check=True)
    status = subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    record = dict(started_at=timestamp,unit=unit+'.service',status=status,command=command,
        added_policy='Greedy-gap',new_scenarios=100,device='cpu',automatic_monitor=False,
        static_preserved=True,merge_when_other_models_complete=True)
    write_json(RUN/'launch.json',record); print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
