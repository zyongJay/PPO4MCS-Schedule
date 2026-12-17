"""Detach this fixed-scale comparison from the interactive session."""
import json
import subprocess
import sys

sys.dont_write_bytecode = True
from experiment import HERE, ROOT, RUN
from protocol import now, write_json


def main():
    RUN.mkdir(exist_ok=True)
    if (RUN/'launch.json').exists():
        old = json.loads((RUN/'launch.json').read_text())
        state = subprocess.check_output(['systemctl','--user','show',old['unit'],
            '--property=ActiveState','--value'],text=True).strip()
        if state in ('active','activating','reloading'): raise RuntimeError('Comparison already running')
    check = json.loads((RUN/'preflight_summary.json').read_text())
    if not check['passed']: raise RuntimeError('All seven full-scene preflights must pass')
    timestamp = now()
    unit = 'ppo-compare-ev700-mcs40-'+timestamp[:19].replace('-','').replace(':','').replace('T','-')
    command = ['systemd-run','--user','--unit='+unit,'--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(RUN/'suite.log'),'--property=StandardError=inherit',
        '--property=Nice=10','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
        '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=PYTHONUNBUFFERED=1',
        str(ROOT/'.venv/bin/python'),'-B','-u',str(HERE/'code/experiment.py'),'--workers','4']
    subprocess.run(command,cwd=ROOT,check=True)
    status = subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    record = dict(started_at=timestamp,unit=unit+'.service',status=status,command=command,
        models=7,total_scenarios=700,workers=4,device='cpu',automatic_monitor=False,
        automatic_tables_and_figures=True,old_results_preserved=True)
    write_json(RUN/'launch.json',record); print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
