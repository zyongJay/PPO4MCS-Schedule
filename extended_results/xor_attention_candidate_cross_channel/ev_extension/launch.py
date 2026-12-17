"""Detach the EV600/700 RL supplement and dependent Static/Random supplements."""
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode=True
CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE.parent))
from protocol import ROOT,verify_sources,now,write_json


def main():
    verify_sources()
    if (CODE/'launch.json').exists(): raise FileExistsError('Supplement already launched')
    timestamp=now()
    unit='ppo-extended-ev600-700-'+timestamp[:19].replace('-','').replace(':','').replace('T','-')
    log=CODE/'suite.log'
    if log.exists(): raise FileExistsError('Existing supplement log')
    command=['systemd-run','--user','--unit='+unit,
        '--property=WorkingDirectory='+str(ROOT),'--property=StandardOutput=append:'+str(log),
        '--property=StandardError=inherit','--property=Nice=10',
        '--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=PYTHONUNBUFFERED=1',
        str(ROOT/'.venv/bin/python'),'-B','-u',str(CODE/'run.py'),
        '--rl-workers','2','--rule-workers','4']
    subprocess.run(command,cwd=ROOT,check=True)
    status=subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    result=dict(started_at=timestamp,unit=unit+'.service',command=command,status=status,
        stdout=str(log),new_cells=30,new_scenarios=3000,rl_workers=2,rule_workers=4,
        rule_prerequisite='original50-cell Static/Random suite completion',
        automatic_plot=True,image_formats=['png','svg'],automatic_followup=False)
    write_json(CODE/'launch.json',result); print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    from launch_best880 import main as best880_main
    best880_main()
