"""Add Greedy-gap without editing or disrupting the running seven-policy job."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE/'code'))
import experiment
from protocol import (ROOT, CODE, SEEDS, PLOTS, METRIC_VERSION, case, now, sha,
                      read_csv, write_csv, write_json, source_hashes)

CASE = case(model='Greedy-gap', ev=700, mcs=40)
MODELS = (*experiment.MODELS, 'Greedy-gap')
RUN = HERE/'_run/greedy_gap'
OUT = HERE/'including_greedy'


def worker_main(check):
    import worker
    worker.folder = experiment.output
    if check:
        from detour import install
        agent, Engine, episode, generation = worker.load(CASE)
        runtime = worker.install_environment(CASE); install()
        row = worker.collect(CASE,agent,Engine,episode,SEEDS[0],200,[],None)
        assert episode is None and (row['num_ev'],row['num_mcs'],row['num_fcs'],row['steps']) == (700,40,5,200)
        other = json.loads((experiment.RUN/'preflights/XORSGAT.json').read_text())['rows'][0]
        for k in ('initial_world_sha256','exogenous_sha256'):
            if row[k] != other[k]: raise ValueError('Greedy preflight scene differs: '+k)
        write_json(RUN/'preflight.json',dict(passed=True,tested_at=now(),case=CASE,
            rows=[row],runtime=runtime,generation=generation,paired_with_XORSGAT=True))
        print('GREEDY_PREFLIGHT_PASSED',flush=True)
    else:
        sys.argv = [str(CODE/'worker.py'),'--case-json',json.dumps(CASE)]
        worker.main()


def union(rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    return [{k:row.get(k) for k in fields} for row in rows]


def summarize():
    all_cases = [*experiment.cases(), CASE]
    tables = OUT/'tables'; figures = OUT/'figures'
    tables.mkdir(parents=True,exist_ok=True); figures.mkdir(exist_ok=True)
    summaries,scenes,compact,inputs,identity = [],[],[],{},None
    for c in all_cases:
        if not experiment.completed(c): raise ValueError('Incomplete model: '+c['model'])
        d = experiment.output(c)
        s = json.loads((d/'summary.json').read_text()); rows = read_csv(d/'scenarios.csv')
        if s['case'] != c: raise ValueError('Wrong case')
        pairs = [(r['initial_world_sha256'],r['exogenous_sha256']) for r in rows]
        if identity is not None and identity != pairs: raise ValueError('Models use different scenes')
        identity = pairs
        if any((int(r['num_ev']),int(r['num_mcs']),int(r['num_fcs']),int(r['steps'])) != (700,40,5,200)
               or r['model'] != c['model'] for r in rows): raise ValueError('Wrong scene metadata')
        for metric in PLOTS:
            xs = [float(r[metric]) for r in rows if r[metric] not in ('',None)]
            if len(xs) != s[metric+'_valid_scenarios']: raise ValueError('Wrong valid count')
            if xs and not math.isclose(statistics.fmean(xs),s[metric],rel_tol=0,abs_tol=1e-8):
                raise ValueError('Wrong metric mean')
        for r in rows: r['avg_mcs_movement_cost'] = float(r['mcs_cost'])/40
        s['avg_mcs_movement_cost'] = statistics.fmean(r['avg_mcs_movement_cost'] for r in rows)
        summaries.append(s); scenes.extend(rows)
        compact.append(dict(model=c['model'],num_ev=700,num_mcs=40,num_fcs=5,scenarios=100,
            checkpoint_episode=rows[0]['checkpoint_episode'],**{m:s[m] for m in PLOTS},
            avg_mcs_movement_cost=s['avg_mcs_movement_cost'],
            mcs_ev_charging_net_profit=s['mcs_ev_charging_net_profit'],
            fcs_ev_charging_profit=s['fcs_ev_charging_profit']))
        for name in ('scenarios.csv','summary.json','manifest.json','completed.json'):
            inputs[str((d/name).relative_to(HERE))] = sha(d/name)
    write_json(tables/'combined_summary.json',summaries)
    write_csv(tables/'combined_summary.csv',union([{**s['case'],**{k:v for k,v in s.items() if k!='case'}} for s in summaries]))
    write_csv(tables/'all_scenarios.csv',union(scenes)); write_csv(tables/'comparison_data.csv',compact)
    os.environ.setdefault('MPLCONFIGDIR',str(RUN/'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics = {('avg_mcs_movement_cost' if m=='mcs_cost' else m):
        (stem,'Average MCS movement cost (CNY/MCS)' if m=='mcs_cost' else ylabel)
        for m,(stem,ylabel) in PLOTS.items()}
    colors = ['#800080','#1f77b4','#e377c2','#7f7f7f','#2ca02c','#ff7f0e','#8c564b','#17becf']
    plots = {}
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,
                         'figure.facecolor':'white','axes.facecolor':'white'}):
        for metric,(stem,ylabel) in metrics.items():
            values = [r[metric] for r in compact]
            fig,ax = plt.subplots(figsize=(10,5.5),layout='constrained')
            ax.bar(range(len(MODELS)),[float('nan') if v is None else v for v in values],color=colors)
            ax.set_xticks(range(len(MODELS)),MODELS,rotation=25,ha='right')
            ax.set_ylabel(ylabel); ax.set_title('EV=700, MCS=40, FCS=5')
            ax.grid(axis='y',linestyle='--',alpha=.3); ax.set_axisbelow(True)
            if metric=='charge_success_rate': ax.set_ylim(0,1)
            files = {}
            for ext in ('png','svg'):
                p = figures/(stem+'.'+ext); fig.savefig(p,dpi=300); files[p.name] = sha(p)
            plt.close(fig)
            plots[metric] = dict(values_by_model=dict(zip(MODELS,values)),files=files)
    if any(sha(HERE/p) != digest for p,digest in inputs.items()): raise ValueError('Cell data changed')
    write_json(OUT/'results_manifest.json',dict(generated_at=now(),metric_version=METRIC_VERSION,
        num_ev=700,num_mcs=40,num_fcs=5,models=MODELS,seeds=SEEDS,max_steps=200,
        scenarios_per_model=100,paired_initial_worlds=True,inputs_sha256=inputs,metrics=plots,
        plotted_mcs_cost='fleet total/40 per scene; original total retained',
        profit_parts_saved=['mcs_ev_charging_net_profit','fcs_ev_charging_profit'],
        tables_sha256={p.name:sha(p) for p in tables.glob('*') if p.is_file()},
        original_seven_policy_tables_and_figures_preserved=True,no_training=True))
    print('EIGHT_POLICY_COMPARISON_COMPLETE',flush=True)


def coordinator():
    RUN.mkdir(parents=True,exist_ok=True)
    lock = (RUN/'.run.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources = source_hashes()
    for p in [*sorted((HERE/'code').glob('*.py')),*sorted(Path(__file__).resolve().parent.glob('*.py'))]:
        sources[str(p.relative_to(ROOT))] = sha(p)
    for rel,digest in sources.items():
        target = RUN/'source_snapshot'/rel
        if target.exists():
            if sha(target) != digest: raise ValueError('Source snapshot changed')
        else:
            target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes((ROOT/rel).read_bytes())
    write_json(RUN/'plan.json',dict(started_at=now(),case=CASE,num_fcs=5,seeds=SEEDS,
        max_steps=200,total_new_scenarios=100,source_sha256=sources,device='cpu',
        merge_models=MODELS,no_training=True,original_seven_policy_job_unchanged=True))
    env = dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    command = [sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker']
    with (RUN/'worker.log').open('a') as stream:
        subprocess.run([*command,'--check'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        for attempt in (1,2):
            if experiment.completed(CASE): break
            result = subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode: print('GREEDY_RETRY_PENDING '+str(attempt),flush=True)
    if not experiment.completed(CASE): raise RuntimeError('Greedy incomplete after retries; per-scene errors retained')
    write_json(RUN/'collection_completed.json',dict(finished_at=now(),case=CASE,scenarios=100))
    while not all(experiment.completed(c) for c in experiment.cases()):
        missing = [c['model'] for c in experiment.cases() if not experiment.completed(c)]
        write_json(RUN/'progress.json',dict(updated_at=now(),greedy_scenarios=100,
            phase='waiting_for_original_models_before_eight_policy_summary',pending_models=missing))
        if (experiment.RUN/'incomplete.json').exists():
            raise RuntimeError('Greedy complete, but original seven-model job has incomplete results; merge deferred')
        time.sleep(30)
    if any(sha(ROOT/p) != digest for p,digest in sources.items()): raise ValueError('Frozen source changed')
    summarize()
    write_json(RUN/'completed.json',dict(finished_at=now(),greedy_scenarios=100,
        merged_models=8,merged_scenarios=800,output=str(OUT),old_results_preserved=True))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true'); parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if args.worker: worker_main(args.check)
    else:
        try: coordinator()
        except Exception as exc:
            RUN.mkdir(parents=True,exist_ok=True)
            write_json(RUN/'incomplete.json',dict(failed_at=now(),error=repr(exc),traceback=traceback.format_exc()))
            raise
