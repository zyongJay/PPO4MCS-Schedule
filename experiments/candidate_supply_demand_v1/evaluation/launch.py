"""Detach one CPU evaluation process, sequential Best100 then Latest100."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from .evaluate import OUTPUT, validate
from experiments.candidate_supply_demand_v1 import runtime


def main():
    for kind in ('best','latest'): validate(kind)
    if OUTPUT.exists(): raise FileExistsError('Do not overwrite an evaluation')
    log = runtime.OUTPUT.parent / 'best_latest_fixed100_20261029.stdout.log'
    if log.exists(): raise FileExistsError('Inspect existing evaluation log before retrying')
    timestamp = datetime.now(ZoneInfo('Asia/Shanghai'))
    unit = 'ppo-candidate-sd-best-latest-fixed100-' + timestamp.strftime('%Y%m%d-%H%M%S')
    command = ['systemd-run','--user','--unit='+unit,
        '--property=WorkingDirectory='+str(ROOT),'--property=StandardOutput=append:'+str(log),
        '--property=StandardError=inherit','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
        '--setenv=PYTHONUNBUFFERED=1',str(ROOT/'.venv/bin/python'),'-u','-m',
        'experiments.candidate_supply_demand_v1.evaluation.evaluate','--device','cpu']
    subprocess.run(command,check=True,cwd=ROOT)
    status = subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus,InvocationID'],text=True)
    record = dict(unit=unit+'.service',started_at=timestamp.isoformat(),status=status,command=command,
        output=str(OUTPUT),stdout=str(log),models=dict(best=800,latest=1500),
        scenarios_per_model=100,seed_start=4100,seed_end=4199,max_steps=200,
        device='cpu',greedy=True,automatic_followup=False)
    (runtime.OUTPUT.parent/'best_latest_fixed100_20261029.launch.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__': main()
