"""Plot saved legacy detours only; never mutate evaluation code or raw results."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
SWEEP = OUT.parent
sys.path.insert(0,str(SWEEP/'code'))
from experiment import MODELS,EVS,output,completed,case,ROOT
from protocol import SEEDS,read_csv,write_csv,write_json,sha,now


def render(ev_counts,label):
    summaries,scenes,inputs,paired = [],[],{},{}
    for n in ev_counts:
        for model in MODELS:
            c = case(model=model,ev=n,mcs=40)
            if not completed(c): raise ValueError('Incomplete input: '+model+' EV'+str(n))
            path = output(c)/'scenarios.csv'; rows = read_csv(path)
            inputs[str(path.relative_to(ROOT))] = sha(path)
            if [int(r['scenario_seed']) for r in rows]!=SEEDS: raise ValueError('Wrong seeds')
            identities = [(r['initial_world_sha256'],r['exogenous_sha256']) for r in rows]
            if n in paired and paired[n]!=identities: raise ValueError('Unpaired scenarios')
            paired[n] = identities
            cell = []
            for row in rows:
                if (int(row['num_ev']),int(row['num_mcs']),int(row['num_fcs']),int(row['steps']))!=(n,40,5,200):
                    raise ValueError('Wrong scenario metadata')
                count = float(row['detour_ev_count']); total = float(row['legacy_ev_detour_total_km'])
                if not count.is_integer() or count<0 or not math.isfinite(total): raise ValueError('Invalid detour data')
                old = total/count if count else None
                new = float(row['avg_ev_detour_distance_km']) if row['avg_ev_detour_distance_km'] else None
                record = dict(model=model,num_ev=n,num_mcs=40,num_fcs=5,scenario_seed=int(row['scenario_seed']),
                    detour_ev_count=int(count),legacy_ev_detour_total_km=total,
                    legacy_avg_ev_detour_distance_km=old,actual_avg_ev_detour_distance_km=new,
                    legacy_detour_negative_count=int(float(row['legacy_detour_negative_count'])),
                    legacy_detour_negative_total_km=float(row['legacy_detour_negative_total_km']))
                cell.append(record); scenes.append(record)
            valid = [r['legacy_avg_ev_detour_distance_km'] for r in cell if r['legacy_avg_ev_detour_distance_km'] is not None]
            actual = [r['actual_avg_ev_detour_distance_km'] for r in cell if r['actual_avg_ev_detour_distance_km'] is not None]
            summaries.append(dict(model=model,num_ev=n,num_mcs=40,num_fcs=5,scenarios=100,
                valid_scenarios=len(valid),legacy_avg_ev_detour_distance_km=statistics.fmean(valid) if valid else None,
                legacy_std_across_scenarios=statistics.pstdev(valid) if valid else None,
                actual_avg_ev_detour_distance_km=statistics.fmean(actual) if actual else None,
                legacy_negative_ev_count=sum(r['legacy_detour_negative_count'] for r in cell),
                legacy_negative_total_km=sum(r['legacy_detour_negative_total_km'] for r in cell)))
    tables,figures = OUT/'tables',OUT/'figures'
    tables.mkdir(parents=True,exist_ok=True); figures.mkdir(exist_ok=True)
    summary_path = tables/(label+'_summary.csv'); raw_path = tables/(label+'_scenarios.csv')
    write_csv(summary_path,summaries); write_csv(raw_path,scenes)
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'_run/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#800080','#1f77b4','#e377c2','#7f7f7f','#2ca02c','#ff7f0e','#8c564b','#17becf']
    markers = ['s','o','^','v','D','P','X','h']
    lookup = {(r['model'],r['num_ev']):r for r in summaries}
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':'white','axes.facecolor':'white'}):
        fig,ax = plt.subplots(figsize=(10,5.8),layout='constrained')
        if len(ev_counts)==1:
            values = [lookup[m,ev_counts[0]]['legacy_avg_ev_detour_distance_km'] for m in MODELS]
            ax.bar(range(len(MODELS)),[float('nan') if v is None else v for v in values],color=colors)
            ax.set_xticks(range(len(MODELS)),MODELS,rotation=25,ha='right')
            ax.set_title('EV=700, MCS=40, FCS=5 — legacy detour')
            stem = 'ev_detour_distance_ev700_legacy'
        else:
            for i,m in enumerate(MODELS):
                values = [lookup[m,n]['legacy_avg_ev_detour_distance_km'] for n in ev_counts]
                ax.plot(ev_counts,[float('nan') if v is None else v for v in values],
                    color=colors[i],marker=markers[i],linestyle='-' if i==0 else '--',
                    markerfacecolor='white',linewidth=1.8 if i==0 else 1.3,label=m)
            ax.set_xticks(ev_counts); ax.set_xlabel('Number of EVs')
            ax.set_title('MCS=40, FCS=5 — legacy detour'); ax.legend(frameon=False,ncol=2,fontsize=8.5)
            stem = 'ev_detour_distance_vs_evs_legacy'
        ax.set_ylabel('Average EV charging detour (km/matched EV, legacy)')
        ax.grid(axis='y',linestyle='--',alpha=.3); ax.set_axisbelow(True)
        files = {}
        for ext in ('png','svg'):
            p = figures/(stem+'.'+ext); fig.savefig(p,dpi=300); files[str(p.relative_to(OUT))] = sha(p)
        plt.close(fig)
    if any(sha(ROOT/p)!=v for p,v in inputs.items()): raise ValueError('Raw data changed during plotting')
    report = dict(generated_at=now(),model_count=len(MODELS),models=MODELS,ev_counts=list(ev_counts),
        num_mcs=40,num_fcs=5,scenes=len(scenes),seeds=SEEDS,inputs_sha256=inputs,
        formula='equal mean over scenes of legacy_ev_detour_total_km / detour_ev_count; zero-count scenes excluded',
        legacy_values_not_clipped=True,warning='legacy distances retain initialization/track-index bias, including negative values',
        actual_metric_and_raw_inputs_unchanged=True,no_new_simulation=True,
        tables_sha256={str(p.relative_to(OUT)):sha(p) for p in (summary_path,raw_path)},files=files)
    write_json(OUT/(label+'_manifest.json'),report)
    print('LEGACY_PLOT_COMPLETE '+stem,flush=True)


def main(wait):
    (OUT/'_run').mkdir(parents=True,exist_ok=True)
    lock = (OUT/'_run/.plot.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not wait:
        render((700,),'ev700')
        if all(completed(case(model=m,ev=n,mcs=40)) for n in EVS for m in MODELS):
            render((*EVS,700),'ev_scale')
        return
    while not (SWEEP/'_run/completed.json').exists():
        incomplete = SWEEP/'_run/incomplete.json'
        if incomplete.exists(): raise RuntimeError('GPU test reported incomplete work; old-metric full plot deferred')
        done = sum(completed(case(model=m,ev=n,mcs=40)) for n in EVS for m in MODELS)
        write_json(OUT/'_run/progress.json',dict(updated_at=now(),phase='waiting_for_full_EV_sweep',
            complete_new_cells=done,total_new_cells=32,ev700_plot_ready=(OUT/'ev700_manifest.json').exists()))
        time.sleep(30)
    render((*EVS,700),'ev_scale')
    write_json(OUT/'_run/completed.json',dict(finished_at=now(),ev_counts=[*EVS,700],model_count=8))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-sweep',action='store_true')
    args = parser.parse_args()
    try: main(args.wait_for_sweep)
    except Exception as exc:
        (OUT/'_run').mkdir(parents=True,exist_ok=True)
        write_json(OUT/'_run/incomplete.json',dict(failed_at=now(),error=repr(exc)))
        raise
