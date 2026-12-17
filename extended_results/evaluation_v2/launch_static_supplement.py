"""Start only this Static supplement as an independent user service."""
import json
import subprocess
import sys

sys.dont_write_bytecode=True
from protocol import CODE,EXT,ROOT,now,write_json


def main():
    job=EXT/'Static/metrics_v2';job.mkdir(parents=True,exist_ok=True)
    if (job/'launch.json').exists():
        previous=json.loads((job/'launch.json').read_text())
        state=subprocess.check_output(['systemctl','--user','show',previous['unit'],'--property=ActiveState','--value'],text=True).strip()
        if state in ('active','activating','reloading'):raise RuntimeError('Static supplement already running')
    timestamp=now();unit='ppo-static-business8-'+timestamp[:19].replace('-','').replace(':','').replace('T','-')
    log=job/'suite.log'
    command=['systemd-run','--user','--unit='+unit,'--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(log),'--property=StandardError=inherit','--property=Nice=10',
        '--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=PYTHONUNBUFFERED=1',
        str(ROOT/'.venv/bin/python'),'-B','-u',str(CODE/'static_supplement.py'),'--workers','4']
    subprocess.run(command,cwd=ROOT,check=True)
    status=subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    record=dict(started_at=timestamp,unit=unit+'.service',status=status,command=command,
        workers=4,device='cpu',scenarios=700,auto_replot_comparison=True,automatic_monitor=False)
    write_json(job/'launch.json',record);print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
