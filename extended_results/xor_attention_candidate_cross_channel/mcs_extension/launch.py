"""Start only this CPU evaluation suite as an independent user service."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

sys.dont_write_bytecode=True
CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE.parent))
from protocol import ROOT,HERE,verify_sources,write_json


def main():
    verify_sources()
    if (CODE/'launch.json').exists(): raise FileExistsError('Already launched')
    timestamp=datetime.now(ZoneInfo('Asia/Shanghai'))
    unit='ppo-extended-mcs20-50-fixed100-'+timestamp.strftime('%Y%m%d-%H%M%S')
    log=HERE/'logs/mcs_extension_suite.log'
    log.parent.mkdir(exist_ok=True)
    if log.exists(): raise FileExistsError('Existing suite log')
    command=['systemd-run','--user','--unit='+unit,
        '--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(log),'--property=StandardError=inherit',
        '--property=Nice=10','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
        '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
        '--setenv=PYTHONUNBUFFERED=1',str(ROOT/'.venv/bin/python'),'-B','-u',str(CODE/'run.py'),'--workers','4']
    subprocess.run(command,cwd=ROOT,check=True)
    status=subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    record=dict(unit=unit+'.service',started_at=timestamp.isoformat(),command=command,
        status=status,stdout=str(log),workers=4,new_cells=20,scenarios_per_cell=100,
        output=str(HERE),automatic_plot=True,image_formats=['png','svg'],
        automatic_followup=False)
    write_json(CODE/'launch.json',record)
    print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    from launch_best880 import main as best880_main
    best880_main()
