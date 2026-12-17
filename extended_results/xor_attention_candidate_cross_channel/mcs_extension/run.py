"""Run20 extra cells, preserving the completed M10 tests, then plot25 cells."""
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
CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE.parent))
from protocol import (ROOT,HERE,CHECKPOINT,EV_COUNTS,SEEDS,directory,verify_sources,
                      now,sha,read_csv,write_json)

MCS_COUNTS=(20,30,40,50)
CASES=[(m,n) for n in reversed(EV_COUNTS) for m in reversed(MCS_COUNTS)]
LOGS=HERE/'logs/mcs_extension'


def execute(case,check=False):
    m,n=case
    command=[sys.executable,'-B','-u',str(CODE/'evaluate_scale.py'),'--mcs',str(m),'--evs',str(n)]
    if check: command.append('--check')
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    LOGS.mkdir(parents=True,exist_ok=True)
    path=LOGS/f'{"check_" if check else ""}m{m}_ev{n}.log'
    with path.open('x') as stream:
        subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    print(f'{"VALIDATED" if check else "FINISHED"} M={m} EV={n}',flush=True)


def original_results():
    files={}
    for evs in EV_COUNTS:
        out=directory(evs)
        done=json.loads((out/'completed.json').read_text())
        summary=json.loads((out/'summary.json').read_text())
        rows=read_csv(out/'scenarios.csv')
        if (done['scenarios'],summary['checkpoint_episode'],summary['num_mcs'])!=(100,800,10):
            raise ValueError('Invalid original M10 result')
        if [int(r['scenario_seed']) for r in rows]!=SEEDS:
            raise ValueError('Original test seeds mismatch')
        names=['summary.json','scenarios.csv','manifest.json','completed.json']
        if (out/'scene_identities.json').is_file(): names.append('scene_identities.json')
        for name in names:
            path=out/name; files[str(path.relative_to(ROOT))]=sha(path)
    return files


def check_pairing():
    canonical=json.loads((directory(500)/'scene_identities.json').read_text())
    largest=json.loads((directory(500,50)/'scene_identities.json').read_text())
    if [r['scenario_seed'] for r in canonical]!=SEEDS:
        raise ValueError('Wrong canonical scenario seeds')
    for m,n in CASES:
        group=json.loads((directory(n,m)/'scene_identities.json').read_text())
        if [r['scenario_seed'] for r in group]!=SEEDS:
            raise ValueError('New scenario seeds differ')
        for ref,extra,current in zip(canonical,largest,group):
            if (current['fcs_positions_sha256']!=ref['fcs_positions_sha256']
                    or current['mcs_prefix_10_sha256']!=ref['mcs_positions_sha256']):
                raise ValueError(f'Original provider placements differ:M{m}/EV{n}')
            for count in EV_COUNTS:
                if count<=n and current[f'ev_prefix_{count}_sha256']!=ref[f'ev_prefix_{count}_sha256']:
                    raise ValueError(f'Exogenous EV scenario changed:M{m}/EV{n}')
            for count in (10,20,30,40,50):
                if count<=m and current[f'mcs_prefix_{count}_sha256']!=extra[f'mcs_prefix_{count}_sha256']:
                    raise ValueError('Additional MCS placements are not nested')
    write_json(CODE/'pairing_audit.json',dict(passed=True,seeds=SEEDS,
        cells=20,original_FCS_positions_equal=True,original10_MCS_positions_equal=True,
        EV_inputs_and_tracks_equal=True,additional_MCS_positions_nested=True,
        initial_matching_may_differ=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=(1,2,4,8),default=4)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    lock=(CODE/'.run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify_sources(); originals=original_results()
    if any(directory(n,m).exists() for m,n in CASES):
        raise FileExistsError('New result directories already exist; do not overwrite')
    if not args.check_only:
        snapshot=CODE/'source_snapshot'; snapshot.mkdir(exist_ok=False)
        for path in (*CODE.glob('*.py'),HERE/'plot_results.py',HERE/'protocol.py'):
            target=snapshot/('mcs_extension' if path.parent==CODE else 'extended_results')/path.name
            target.parent.mkdir(exist_ok=True); shutil.copy2(path,target)
        write_json(CODE/'run_manifest.json',dict(started_at=now(),checkpoint=str(CHECKPOINT),
            checkpoint_sha256=sha(CHECKPOINT),checkpoint_episode=800,workers=args.workers,
            mcs_counts=MCS_COUNTS,ev_counts=EV_COUNTS,fcs=5,seeds=SEEDS,max_steps=200,
            new_cells=20,new_scenarios=2000,reused_M10_result_sha256=originals,
            device='cpu',training_or_finetuning=False,automatic_followup=False,
            expected_figures=['success_rate_vs_evs.png','success_rate_vs_evs.svg'],
            original_plot_source=str((HERE/'source_history/m10_v1/plot_results.py').relative_to(ROOT))))
    execute((10,300),check=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda case:execute(case,True),CASES))
    if args.check_only:
        print('ALL_PREFLIGHTS_PASSED',flush=True); return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute,CASES))
    check_pairing()
    if original_results()!=originals:
        raise ValueError('Original M10 result files changed')
    subprocess.run([sys.executable,'-B',str(HERE/'plot_results.py'),
                    '--mcs-counts','10','20','30','40','50'],cwd=ROOT,check=True)
    verify_sources()
    write_json(CODE/'completed.json',dict(completed_at=now(),new_cells=20,new_scenarios=2000,
        total_cells=25,scenarios_per_cell=100,mcs_counts=[10,*MCS_COUNTS],ev_counts=EV_COUNTS,
        checkpoint_episode=800,pairing_passed=True,original_M10_results_unchanged=True,
        image_formats=['png','svg']))
    print('ALL_COMPLETE '+str(CODE),flush=True)


if __name__=='__main__':
    from run_best880 import main as best880_main
    best880_main()
