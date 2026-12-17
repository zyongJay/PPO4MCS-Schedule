"""Run both25-cell rule suites, verify pairing, and render six figures each."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode=True
from protocol import (CODE,ROOT,REFERENCE,SEEDS,EV_COUNTS,MCS_COUNTS,POLICIES,
                      output,cell,references,verify_physics,now,sha,read_csv,write_json)

CASES=[(policy,m,n) for n in reversed(EV_COUNTS) for m in reversed(MCS_COUNTS) for policy in POLICIES]


def execute(case,check=False):
    policy,m,n=case
    command=[sys.executable,'-B','-u',str(CODE/'evaluate_scale.py'),
             '--policy',policy,'--mcs',str(m),'--evs',str(n)]
    if check: command.append('--check')
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    logs=output(policy)/'logs'; logs.mkdir(parents=True,exist_ok=True)
    path=logs/f'{"check_" if check else ""}m{m}_ev{n}.log'
    with path.open('x') as stream:
        subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    print(f'{"VALIDATED" if check else "FINISHED"} {policy} M={m} EV={n}',flush=True)


def audit(policy):
    for m in MCS_COUNTS:
        for n in EV_COUNTS:
            folder=cell(policy,m,n)
            done=json.loads((folder/'completed.json').read_text())
            rows=read_csv(folder/'scenarios.csv'); reference,_=references(m,n)
            if done['scenarios']!=100 or [int(r['scenario_seed']) for r in rows]!=SEEDS:
                raise ValueError('Incomplete formal cell')
            for current,ref in zip(rows,reference):
                if current['initial_world_sha256']!=ref['initial_world_sha256']:
                    raise ValueError('Final pairing audit failed')
                if int(current['steps'])!=200: raise ValueError('Wrong horizon')
    write_json(output(policy)/'pairing_audit.json',dict(passed=True,scenarios=2500,
        cells=25,all_initial_physical_states_equal_to_RL=True,seeds=SEEDS))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=(1,2,4,8),default=4)
    args=parser.parse_args()
    lock=(CODE/'.run.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify_physics()
    if any(cell(p,m,n).exists() for p,m,n in CASES):
        raise FileExistsError('Refuse to overwrite an existing rule test')
    frozen={}
    for m in MCS_COUNTS:
        for n in EV_COUNTS:
            _,hashes=references(m,n); frozen.update(hashes)
    snapshot=CODE/'source_snapshot'; snapshot.mkdir(exist_ok=False)
    for path in CODE.glob('*.py'): shutil.copy2(path,snapshot/path.name)
    write_json(CODE/'run_manifest.json',dict(started_at=now(),policies=list(POLICIES.values()),
        fcs=5,mcs_counts=MCS_COUNTS,ev_counts=EV_COUNTS,seeds=SEEDS,max_steps=200,
        workers=args.workers,new_cells=50,new_scenarios=5000,reference_result_sha256=frozen,
        neural_forward=False,reward_computation=False,automatic_followup=False))
    for policy in POLICIES:
        folder=output(policy); folder.mkdir(exist_ok=True)
        (folder/'README.md').write_text(
            f'# {POLICIES[policy]} cross-size tests\n\n'
            'FCS5; MCS10/20/30/40/50; EV100/200/300/400/500. Each cell uses100 fixed seeds4100–4199,200steps.\n'
            'Policy and physical rules reuse experiments/baselines; initial states must match the completed XOR-Attention tests.\n'
            'Reusable evaluation/plot interfaces are in ../rule_baselines/. No training, checkpoints, reward, neural observations or inference.\n'
            'Six KPI figures use the same MCS colors/markers and are saved only as PNG/SVG. Per-cell CSV and summaries include all business metrics and standard deviations.\n'
            'Static stays during Serve but allows service and recharge travel. Random samples legal IDs uniformly including Stay; padding is never selectable.\n')
    # First prove both existing policies reproduce their historical reference
    # scale exactly for a complete200-step scene, not only initial placement.
    for policy in POLICIES: execute((policy,10,300),check=True)
    rest=[case for case in CASES if case[1:]!=(10,300)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda case:execute(case,True),rest))
    print('ALL50_PREFLIGHTS_PASSED',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute,CASES))
    for policy in POLICIES:
        audit(policy)
        subprocess.run([sys.executable,'-B',str(CODE/'plot_results.py'),'--policy',policy],cwd=ROOT,check=True)
        write_json(output(policy)/'completed.json',dict(completed_at=now(),policy=POLICIES[policy],
            cells=25,scenarios=2500,scenarios_per_cell=100,seeds=SEEDS,pairing_passed=True,
            image_formats=['png','svg']))
    verify_physics()
    for relative,digest in frozen.items():
        if sha(ROOT/relative)!=digest: raise ValueError('RL reference result changed')
    write_json(CODE/'completed.json',dict(completed_at=now(),policies=list(POLICIES.values()),
        cells=50,scenarios=5000,all_initial_states_paired_to_RL=True,
        reference_results_unchanged=True,image_formats=['png','svg']))
    print('ALL_COMPLETE '+str(CODE),flush=True)


if __name__=='__main__': main()
