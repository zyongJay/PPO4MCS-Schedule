"""Seven user-selected policies, eight line charts, saved fixed scenes only.

One canonical PNG/SVG pair per metric; no duplicate models_* image aliases.
Fleet-total mcs_cost remains in tables; only the plotted cost is per MCS.
"""
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CODE = BASE/'evaluation_v2'
sys.path.insert(0,str(CODE))
from protocol import (MODELS as ORIGINAL_MODELS, EVS, SEEDS, ENTRIES, METRIC_VERSION, PLOTS,
                      views, folder, read_csv, write_csv, write_json, sha, key)

MODELS = tuple('Static' if name=='Greedy-gap' else name for name in ORIGINAL_MODELS)
STATIC_MISSING = ('avg_ev_detour_distance_km','avg_mcs_ev_charging_revenue')

AVG_COST = 'avg_mcs_movement_cost'
METRICS = {AVG_COST if key=='mcs_cost' else key:
           ('mcs_cost','Average MCS movement cost (CNY/MCS)') if key=='mcs_cost' else value
           for key,value in PLOTS.items()}
COLORS = ['#800080','#1f77b4','#e377c2','#7f7f7f','#2ca02c','#ff7f0e','#8c564b']
MARKERS = ['s','o','^','v','D','P','X']
STYLES = {name:dict(color=COLORS[i],marker=MARKERS[i],linestyle='-' if i==0 else '--')
          for i,name in enumerate(MODELS)}


def comparison_cases():
    return [{**c,'model':'Static'} if c['model']=='Greedy-gap' else c for c in views()['models']]


def load_static(c):
    """Prefer completed supplementary data; otherwise preserve the six old KPIs."""
    d=BASE/'Static/metrics_v2/cells'/key(c)
    if (d/'completed.json').is_file() and json.loads((d/'completed.json').read_text()).get('metric_version')==METRIC_VERSION:
        return d,False
    return BASE/'Static'/f'result_5_10_{c["ev"]}',True


def union_rows(rows):
    fields=dict.fromkeys(k for row in rows for k in row)
    return [{k:row.get(k) for k in fields} for row in rows]


def load_results():
    summaries,scenes,inputs,paired,directories = [],[],{},{},[]
    for name,entry in ENTRIES.items():
        if sha(entry['checkpoint'])!=entry['checkpoint_sha256']:
            raise ValueError('Registered checkpoint changed: '+name)
    for c in comparison_cases():
        d,legacy=load_static(c) if c['model']=='Static' else (folder(c),False)
        summary=json.loads((d/'summary.json').read_text())
        manifest=json.loads((d/'manifest.json').read_text())
        done=json.loads((d/'completed.json').read_text())
        rows=read_csv(d/'scenarios.csv')
        if legacy:
            if (summary['policy'],summary['num_ev'],summary['num_mcs'],summary['num_fcs'],summary['scenarios'],done['scenarios'])!=('Static',c['ev'],10,5,100,100):
                raise ValueError('Wrong legacy Static configuration')
            summary['case']=c
            for row in rows:
                row.update(model='Static',checkpoint_episode=None,ev_energy_mean_kwh=40,
                    ev_energy_std_kwh=16,low_power_threshold_kwh=10,maximum_matching_wait_min=20)
                row['mcs_ev_charging_net_profit']=float(row['mcs_ev_charging_profit'])-float(row['mcs_nonservice_movement_cost'])
                for metric in STATIC_MISSING:row[metric]=None
            summary['mcs_ev_charging_net_profit']=summary['mcs_ev_charging_profit']-summary['mcs_nonservice_movement_cost']
            for metric in PLOTS:
                if metric in STATIC_MISSING:summary[metric]=None
                summary[metric+'_valid_scenarios']=0 if metric in STATIC_MISSING else 100
        if (not legacy and (summary['case']!=c or manifest['case']!=c or done['case']!=c
                or done['scenarios']!=100 or len(rows)!=100
                or done.get('metric_version')!=METRIC_VERSION or manifest.get('metric_version')!=METRIC_VERSION)):
            raise ValueError('Wrong/incomplete plot source: '+str(d))
        if manifest.get('checkpoint_sha256')!=ENTRIES.get(c['model'],{}).get('checkpoint_sha256'):
            raise ValueError('Wrong registered model checkpoint')
        if [int(r['scenario_seed']) for r in rows]!=SEEDS or any(
                int(r['steps'])!=200 or int(r['num_mcs'])!=10 or int(r['num_fcs'])!=5
                or int(r['num_ev'])!=c['ev'] or r['model']!=c['model'] for r in rows):
            raise ValueError('Different scene protocol')
        # Legacy Static records the same complete initial physical-state identity.
        identity=[r['initial_world_sha256'] for r in rows]
        if c['ev'] in paired and paired[c['ev']]!=identity:
            raise ValueError('Models do not share the same exogenous scenes')
        paired[c['ev']]=identity
        for key in PLOTS:
            xs=[float(r[key]) for r in rows if r[key] not in ('',None)]
            if (len(xs)!=summary[key+'_valid_scenarios'] or (not xs and summary[key] is not None)
                    or (xs and not math.isclose(statistics.fmean(xs),summary[key],rel_tol=0,abs_tol=1e-8))):
                raise ValueError('Raw scene/summary mismatch: '+key)
        # Derive from original totals, so repeated plotting cannot divide twice.
        for row in rows:row[AVG_COST]=float(row['mcs_cost'])/int(row['num_mcs'])
        summary[AVG_COST]=statistics.fmean(r[AVG_COST] for r in rows)
        summary[AVG_COST+'_std_across_scenarios']=statistics.pstdev(r[AVG_COST] for r in rows)
        summary[AVG_COST+'_valid_scenarios']=len(rows)
        if not math.isclose(summary[AVG_COST]*c['mcs'],summary['mcs_cost'],rel_tol=0,abs_tol=1e-8):
            raise ValueError('Fleet-total/per-MCS cost mismatch')
        summaries.append(summary);scenes.extend(rows)
        directories.append(dict(series=c['model'],x=c['ev'],directory=str(d.relative_to(BASE))))
        for name in ('summary.json','scenarios.csv','manifest.json','completed.json'):
            p=d/name;inputs[str(p.relative_to(BASE))]=sha(p)
    return summaries,scenes,inputs,directories


def main():
    lock=(HERE/'.plot.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    summaries,scenes,inputs,directories=load_results()
    cases={(r['case']['model'],r['case']['ev']):r for r in summaries}
    flat=union_rows([dict(**r['case'],**{k:v for k,v in r.items() if k!='case'}) for r in summaries])
    write_json(HERE/'models_combined_summary.json',summaries)
    write_csv(HERE/'models_combined_summary.csv',flat)
    write_csv(HERE/'models_all_scenarios.csv',union_rows(scenes))
    compact=[]
    for r in summaries:
        c=r['case']
        compact.append(dict(model=c['model'],num_ev=c['ev'],num_mcs=c['mcs'],num_fcs=5,scenarios=100,
            checkpoint_episode=ENTRIES.get(c['model'],{}).get('checkpoint_episode'),
            **{k:r[k] for k in METRICS},mcs_cost=r['mcs_cost'],
            mcs_ev_charging_net_profit=r['mcs_ev_charging_net_profit'],
            fcs_ev_charging_profit=r['fcs_ev_charging_profit']))
    write_csv(HERE/'comparison_data.csv',compact)
    cost_data=[dict(model=r['model'],num_ev=r['num_ev'],num_mcs=r['num_mcs'],
        num_fcs=r['num_fcs'],scenarios=100,checkpoint_episode=r['checkpoint_episode'],
        mcs_cost=r['mcs_cost'],avg_mcs_movement_cost=r[AVG_COST]) for r in compact]
    cost_scenes=[dict(model=r['model'],num_ev=int(r['num_ev']),num_mcs=int(r['num_mcs']),
        num_fcs=int(r['num_fcs']),scenario_seed=int(r['scenario_seed']),
        mcs_cost=float(r['mcs_cost']),avg_mcs_movement_cost=r[AVG_COST]) for r in scenes]
    write_csv(HERE/'mcs_cost_vs_evs_data.csv',cost_data)
    write_csv(HERE/'mcs_cost_vs_evs_scenarios.csv',cost_scenes)
    plots={}
    with tempfile.TemporaryDirectory(prefix='seven-model-comparison-mpl-') as cache:
        os.environ.setdefault('MPLCONFIGDIR',cache)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FormatStrFormatter
        with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,
                             'figure.facecolor':'white','axes.facecolor':'white',
                             'svg.hashsalt':'seven-policy-eight-kpi-comparison-v1'}):
            for key,(stem,ylabel) in METRICS.items():
                fig,ax=plt.subplots(figsize=(8.5,5.3),layout='constrained')
                points={}
                for i,name in enumerate(MODELS):
                    ys=[cases[name,n][key] for n in EVS];points[name]=ys
                    if all(y is None for y in ys):continue
                    ax.plot(EVS,ys,**STYLES[name],linewidth=1.8 if i==0 else 1.3,
                            markersize=5,markerfacecolor='white',label=name,clip_on=False)
                ax.set_xlabel('Number of EVs');ax.set_ylabel(ylabel)
                ax.set_xticks(EVS);ax.set_xlim(min(EVS),max(EVS))
                ax.grid(True,axis='both',linestyle='--',linewidth=.6,alpha=.3)
                if key=='charge_success_rate':
                    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'));ax.set_ylim(top=1.)
                legend=ax.legend(frameon=False,fontsize=8.5,ncol=2)
                available=[name for name in MODELS if any(y is not None for y in points[name])]
                if [t.get_text() for t in legend.get_texts()]!=available:
                    raise ValueError('Wrong comparison legend')
                if 'Static' not in available:
                    ax.text(.02,.02,'Static: supplementary test pending',transform=ax.transAxes,fontsize=8,color='#666666')
                files={}
                for extension in ('png','svg'):
                    p=HERE/f'{stem}_vs_evs.{extension}'
                    fig.savefig(p,dpi=300,metadata={'Date':None} if extension=='svg' else None)
                    files[p.name]=sha(p)
                plt.close(fig)
                entry=dict(ylabel=ylabel,values_by_model=points,files=files,available_models=available,
                           missing_models=[name for name in MODELS if name not in available])
                if key==AVG_COST:
                    entry.update(source_metric='mcs_cost',plotted_metric=AVG_COST,
                        definition='per scene fleet-total mcs_cost / actual num_mcs; then equal mean of100 scenes',
                        source_total_values={name:[cases[name,n]['mcs_cost'] for n in EVS] for name in MODELS},
                        num_mcs_by_series={name:[10]*len(EVS) for name in MODELS})
                plots[key]=entry
                print('SEVEN_MODEL_PLOT_COMPLETE '+stem,flush=True)
    if any(sha(BASE/p)!=digest for p,digest in inputs.items()):
        raise ValueError('Original per-model evaluation data changed')
    now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    common=dict(generated_at=now,schema='seven_policy_comparison_v1',metric_version=METRIC_VERSION,
        num_mcs=10,num_fcs=5,ev_counts=list(EVS),models=list(MODELS),styles=STYLES,
        seeds=SEEDS,scenarios_per_cell=100,max_steps=200,case_directories=directories,
        inputs_sha256=inputs,paired_exogenous_scenarios=True,background='white',
        aggregation='equal mean of100 scene metrics; success=matched/(matched+failed)',
        plotted_mcs_cost=AVG_COST,original_mcs_cost='fleet total retained in tables and original cells',
        replacement='Static replaces Greedy-gap; original Greedy-gap cell data retained',
        static_missing_metrics_by_ev={str(n):[k for k in STATIC_MISSING if cases['Static',n][k] is None] for n in EVS},
        profit_parts_saved=['mcs_ev_charging_net_profit','fcs_ev_charging_profit'],
        raw_cell_data_unchanged=True,no_new_evaluation=True,no_training=True,
        figures=len(METRICS),image_files=2*len(METRICS),duplicate_image_aliases=False,
        plotting_source_sha256=sha(__file__),
        environment_note='original matching/physics retained, including known reset/track inconsistency; detour reporting uses actual-position geometry',
        tables_sha256={p.name:sha(p) for p in (HERE/'comparison_data.csv',HERE/'models_combined_summary.csv',
            HERE/'models_combined_summary.json',HERE/'models_all_scenarios.csv',
            HERE/'mcs_cost_vs_evs_data.csv',HERE/'mcs_cost_vs_evs_scenarios.csv')})
    write_json(HERE/'plots_manifest.json',dict(**common,metrics=plots))
    print('ALL_SEVEN_MODEL_COMPARISONS_COMPLETE '+str(HERE),flush=True)


if __name__=='__main__':main()
