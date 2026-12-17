"""Start the paired fixed100 job; no live monitoring loop."""
from datetime import datetime
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'plan.json').read_text())
ROOT,OUT=Path(PLAN['root']),Path(PLAN['output'])


def main():
    assert json.loads((OUT/'preflight.json').read_text())['passed']
    assert not (OUT/'launch.json').exists(), 'Refusing duplicate launch'
    stamp=datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')
    unit='ppo-xorsgat-envfixed-paired100-'+stamp
    command=['systemd-run','--user','--unit='+unit,'--property=Type=exec',
        '--property=WorkingDirectory='+str(ROOT),
        '--property=StandardOutput=append:'+str(OUT/'evaluation.stdout.log'),
        '--property=StandardError=inherit','--setenv=OMP_NUM_THREADS=1',
        '--setenv=MKL_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
        '--setenv=PYTHONUNBUFFERED=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
        str(ROOT/'.venv/bin/python'),'-B','-u',str(HERE/'evaluate.py')]
    subprocess.run(command,cwd=ROOT,check=True)
    raw=subprocess.check_output(['systemctl','--user','show',unit+'.service',
        '--property=ActiveState,SubState,MainPID,ExecMainStatus'],text=True)
    state=dict(line.split('=',1) for line in raw.splitlines() if '=' in line)
    record=dict(started_at=datetime.now().astimezone().isoformat(),unit=unit+'.service',
        command=command,output=str(OUT),startup_state=state,
        workers=4,device='cpu',scenes_per_model=100,steps_per_scene=200,
        models=['old_best880','new_best1500'],live_monitoring=False,
        completion_outputs=['summary.csv','summary.json','comparison.csv','paired_differences.csv','scenarios.csv','matching_events.csv','REPORT.md','completed.json'],
        detached='systemd user service; independent of this chat and terminal')
    (OUT/'launch.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    (HERE/'launch.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    assert state['ActiveState']=='active' and int(state['MainPID'])>0
    print(json.dumps({k:v for k,v in record.items() if k!='command'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
