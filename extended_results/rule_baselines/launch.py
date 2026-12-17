"""Start just these two CPU suites in a detached, low-priority user service."""
import json
import subprocess
import sys

sys.dont_write_bytecode=True
from protocol import CODE,ROOT,output,verify_physics,now,write_json


def main():
    verify_physics()
    if (CODE/'launch.json').exists(): raise FileExistsError('Already launched')
    timestamp=now()
    unit='ppo-extended-static-random-'+timestamp[:19].replace('-','').replace(':','').replace('T','-')
    log=CODE/'suite.log'
    if log.exists(): raise FileExistsError('Existing suite log')
    command=['systemd-run','--user','--unit='+unit,
        '--property=WorkingDirectory='+str(ROOT),'--property=StandardOutput=append:'+str(log),
        '--property=StandardError=inherit','--property=Nice=10',
        '--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=PYTHONUNBUFFERED=1',
        str(ROOT/'.venv/bin/python'),'-B','-u',str(CODE/'run.py'),'--workers','4']
    subprocess.run(command,cwd=ROOT,check=True)
    status=subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    record=dict(started_at=timestamp,unit=unit+'.service',status=status,command=command,
        workers=4,stdout=str(log),outputs=[str(output(p)) for p in ('static','random')],
        cells=50,scenarios=5000,automatic_plot=True,image_formats=['png','svg'],automatic_followup=False)
    write_json(CODE/'launch.json',record); print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__': main()
