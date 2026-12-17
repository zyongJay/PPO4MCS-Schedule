"""Launch the wait30-only supplement independently of the desktop session."""
import json
import subprocess
import sys

sys.dont_write_bytecode = True
from protocol import CODE, ROOT, OURS, now, write_json


def main():
    job = OURS/'metrics_v2/waiting/extension_wait30'; job.mkdir(parents=True, exist_ok=True)
    if (job/'launch.json').exists():
        old = json.loads((job/'launch.json').read_text())
        state = subprocess.check_output(['systemctl','--user','show',old['unit'],
                                         '--property=ActiveState','--value'], text=True).strip()
        if state in ('active','activating','reloading'): raise RuntimeError('Wait30 supplement already running')
    timestamp = now()
    unit = 'ppo-xor-wait30-'+timestamp[:19].replace('-','').replace(':','').replace('T','-')
    command = ['systemd-run','--user','--unit='+unit,'--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(job/'suite.log'),'--property=StandardError=inherit',
        '--property=Nice=10','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
        '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
        '--setenv=PYTHONUNBUFFERED=1',str(ROOT/'.venv/bin/python'),'-B','-u',
        str(CODE/'waiting30_supplement.py'),'--workers','4']
    subprocess.run(command, cwd=ROOT, check=True)
    status = subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'], text=True)
    record = dict(started_at=timestamp,unit=unit+'.service',status=status,command=command,
                  workers=4,device='cpu',scenarios=500,auto_update_waiting_plots=True,automatic_monitor=False)
    write_json(job/'launch.json',record); print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
