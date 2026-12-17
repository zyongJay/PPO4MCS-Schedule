"""Supplement Static's two missing KPIs; preserve all previous16 KPI values.

One child interpreter per EV count. Scene/cell errors do not stop independent
work; completed inputs trigger comparison replotting. No trained model is used.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

sys.dont_write_bytecode=True
from protocol import (CODE,EXT,ROOT,EVS,SEEDS,METRIC_VERSION,case,key,now,read_csv,
                      write_json,sha,source_hashes)

JOB=EXT/'Static/metrics_v2'


def output(c): return JOB/'cells'/key(c)


def original(c): return EXT/'Static'/f'result_5_10_{c["ev"]}'


def load_static(c):
    # Reuse only size/physics bootstrap. Discard the Greedy policy immediately;
    # the actual policy/runner below are the same as the historical Static test.
    from loaders import load
    _,_,_,generation=load({**c,'model':'Greedy-gap'})
    from experiments.baselines.static.policy import StaticPolicy
    from experiments.baselines.common.environment import RuleEngine
    return StaticPolicy(),RuleEngine,None,generation


def worker_main(args):
    import worker
    c=case(model='Static',ev=args.ev)
    worker.MODELS=(*worker.MODELS,'Static')
    worker.load=load_static
    worker.folder=output
    worker.legacy_references=lambda c:[original(c)/'scenarios.csv']
    sys.argv=[str(CODE/'worker.py'),'--case-json',json.dumps(c)]
    if args.check:sys.argv+=['--check','--seed',str(args.seed),'--full']
    worker.main()


def completed(c):
    d=output(c)
    if not (d/'completed.json').is_file():return False
    done=json.loads((d/'completed.json').read_text())
    return (done['case']==c and done['scenarios']==100 and done.get('metric_version')==METRIC_VERSION
            and [int(r['scenario_seed']) for r in read_csv(d/'scenarios.csv')]==SEEDS)


def execute(c):
    if completed(c):return
    path=JOB/'logs'/('ev'+str(c['ev'])+'.log')
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    with path.open('a') as stream:
        stream.write('\nATTEMPT_STARTED '+now()+'\n');stream.flush()
        subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker','--ev',str(c['ev'])],
                       cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    if not completed(c):raise RuntimeError('Static cell incomplete')


def coordinator(workers):
    JOB.mkdir(parents=True,exist_ok=True);(JOB/'logs').mkdir(exist_ok=True)
    lock=(JOB/'.run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cases=[case(model='Static',ev=n) for n in EVS]
    sources=source_hashes()
    for p in (CODE/'static_supplement.py',CODE/'launch_static_supplement.py',
              ROOT/'experiments/baselines/static/policy.py',
              ROOT/'experiments/baselines/common/environment.py',
              EXT/'comparison_among_models/plot_results.py'):
        sources[str(p.relative_to(ROOT))]=sha(p)
    snapshot=JOB/'source_snapshot'
    for rel,digest in sources.items():
        p=snapshot/rel
        if p.exists():
            if sha(p)!=digest:raise ValueError('Supplement source snapshot changed')
        else:
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/rel).read_bytes())
    inputs={str((original(c)/name).relative_to(ROOT)):sha(original(c)/name)
            for c in cases for name in ('scenarios.csv','summary.json','manifest.json','completed.json')}
    write_json(JOB/'plan.json',dict(started_at=now(),cases=cases,seeds=SEEDS,steps=200,
        workers=workers,total_scenarios=700,source_sha256=sources,old_result_sha256=inputs,
        policy='StaticPolicy; always Stay for Low, original fixed High/recharge retained',
        metrics='same8 KPIs; check all16 legacy KPIs per scene to1e-8',
        error_policy='continue_other_scenes_and_cells; retry_failed_cells',no_training=True))
    errors={}

    def progress():
        saved=0;done=0
        for c in cases:
            done+=completed(c)
            p=output(c)/'scenarios.csv'
            if p.exists():saved+=len(read_csv(p))
        write_json(JOB/'progress.json',dict(updated_at=now(),completed_cells=done,total_cells=7,
            saved_scenarios=saved,total_scenarios=700,errors=errors))

    progress()
    pending=cases
    for attempt in (1,2):
        failed=[]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(execute,c):c for c in pending}
            for future in as_completed(futures):
                c=futures[future];name=str(c['ev'])
                try:
                    future.result();errors.pop(name,None)
                    print('STATIC_COMPLETE ev'+name,flush=True)
                except Exception as exc:
                    errors[name]=dict(error=repr(exc),traceback=traceback.format_exc(),attempt=attempt)
                    failed.append(c);print('STATIC_CELL_FAILED_OTHERS_CONTINUE ev'+name,flush=True)
                progress()
        pending=failed
        if not pending:break
    intact=all(sha(ROOT/p)==v for p,v in {**sources,**inputs}.items())
    plots=False
    if intact:
        try:
            subprocess.run([sys.executable,'-B',str(EXT/'comparison_among_models/plot_results.py')],cwd=ROOT,check=True)
            plots=True
        except Exception as exc:errors['plot']=dict(error=repr(exc),traceback=traceback.format_exc())
    else:errors['integrity']=dict(error='Source or historical Static data changed')
    done=all(completed(c) for c in cases)
    write_json(JOB/('completed.json' if done and plots else 'incomplete.json'),dict(finished_at=now(),
        completed_cells=sum(completed(c) for c in cases),total_cells=7,all8_metrics=done,
        comparison_plots_updated=plots,errors=errors,original_data_unchanged=intact,no_training=True))
    progress()
    print('STATIC_SUPPLEMENT_COMPLETE' if done and plots else 'STATIC_SUPPLEMENT_INCOMPLETE_ITEMS_RECORDED',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',action='store_true');p.add_argument('--ev',type=int,choices=EVS)
    p.add_argument('--check',action='store_true');p.add_argument('--seed',type=int,choices=SEEDS,default=4100)
    p.add_argument('--workers',type=int,choices=(1,2,4),default=4)
    args=p.parse_args()
    if args.worker:
        if args.ev is None:p.error('--worker requires --ev')
        worker_main(args)
    else:
        try:coordinator(args.workers)
        except Exception as exc:
            JOB.mkdir(parents=True,exist_ok=True)
            write_json(JOB/'incomplete.json',dict(failed_at=now(),error=repr(exc),traceback=traceback.format_exc()))
            raise


if __name__=='__main__':main()
