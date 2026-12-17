"""Run the two authorized formal trainings sequentially, independently of the UI."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STATE = HERE/'results/sequential_formal_20261025'
JOBS = [('gat_d3qn', HERE.parent/'gat_d3qn/results/formal'),
        ('gat_d3qn_original', HERE/'results/formal')]


def record(**values):
    values['updated_at'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    temporary = STATE.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(values,indent=2)+'\n')
    os.replace(temporary,STATE.with_suffix('.json'))
    print(json.dumps(values),flush=True)


def main():
    python = ROOT/'.venv/bin/python'
    # Refuse collisions for both jobs before starting either one.
    for name, output in JOBS:
        if output.exists() and any(output.iterdir()):
            raise RuntimeError('Formal output already exists: '+str(output))
    STATE.parent.mkdir(parents=True,exist_ok=True)
    finished=[]
    for index,(name,output) in enumerate(JOBS):
        log=output.parent/'formal_training_20261025.log'
        record(state='running',current=name,completed=finished,
               pending=[n for n,_ in JOBS[index+1:]],log=str(log),output=str(output))
        command=[str(python),'-u','-m',f'experiments.baselines.{name}.train',
                 '--device','cuda','--episodes','1500','--output-dir',str(output)]
        with log.open('x') as stream:
            child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                env=dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            record(state='running',current=name,pid=child.pid,completed=finished,
                   pending=[n for n,_ in JOBS[index+1:]],log=str(log),output=str(output))
            code=child.wait()
        if code:
            record(state='failed',current=name,exit_code=code,completed=finished,
                   pending=[n for n,_ in JOBS[index+1:]],log=str(log))
            return code
        completed=json.loads((output/'completed.json').read_text())
        if completed['episode'] != 1500:
            record(state='failed',current=name,error='Incomplete training budget',completed=finished)
            return 1
        finished.append(name)
    record(state='complete',completed=finished,pending=[])
    return 0


if __name__=='__main__':
    sys.exit(main())
