"""Four OURS extended views from saved legacy detours; no simulation changes."""
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
BASE = OUT.parent
EXT = BASE.parents[1]
sys.path.insert(0,str(EXT/'evaluation_v2'))
from protocol import (ROOT,SEEDS,METRIC_VERSION,folder,read_csv,write_csv,write_json,sha,now)

SPECS = {
    'scale': ('ev','mcs','Number of EVs','vs_evs'),
    'electricity': ('mean','std','Average residual electricity of EVs(kwh)','vs_mean_electricity'),
    'waiting': ('wait','mcs','Maximum charging delay(min)','vs_maximum_charging_delay'),
    'energy_threshold': ('mean','low','Average residual electricity of EVs(kwh)','vs_mean_electricity'),
}


def render(group,protected):
    xkey,skey,xlabel,suffix = SPECS[group]
    source = BASE/group
    summary_path = source/(group+'_combined_summary.json')
    manifest_path = source/(group+'_plots_manifest.json')
    records = json.loads(summary_path.read_text())
    old_plot = json.loads(manifest_path.read_text())['metrics']['avg_ev_detour_distance_km']
    legend = list(old_plot['values'])
    xs = sorted({r['case'][xkey] for r in records})
    cases = [r['case'] for r in records]
    if len(cases)!=len(legend)*len(xs): raise ValueError('Incomplete factorial view')
    summaries,scenes,inputs,paired = [],[],{},{}
    for p in (summary_path,manifest_path):
        protected[str(p.relative_to(ROOT))] = sha(p)
    for c in cases:
        d = folder(c)
        done = json.loads((d/'completed.json').read_text())
        manifest = json.loads((d/'manifest.json').read_text())
        s = json.loads((d/'summary.json').read_text())
        if (c['model']!='XORSGAT' or done['case']!=c or s['case']!=c or manifest['case']!=c
            or done['scenarios']!=100 or done['metric_version']!=METRIC_VERSION
            or manifest['checkpoint_episode']!=880): raise ValueError('Wrong frozen OURS cell')
        rows = read_csv(d/'scenarios.csv')
        if [int(r['scenario_seed']) for r in rows]!=SEEDS: raise ValueError('Wrong fixed seeds')
        identities = [r['exogenous_sha256'] for r in rows]; pair_key=(c['ev'],c['mcs'])
        if pair_key in paired and paired[pair_key]!=identities: raise ValueError('Unpaired scenarios')
        paired[pair_key] = identities
        cell = []
        for row in rows:
            count = float(row['detour_ev_count']); total = float(row['legacy_ev_detour_total_km'])
            if count<0 or not count.is_integer() or not math.isfinite(total): raise ValueError('Invalid legacy data')
            cell.append(dict(**c,scenario_seed=int(row['scenario_seed']),
                detour_ev_count=int(count),legacy_ev_detour_total_km=total,
                legacy_avg_ev_detour_distance_km=total/count if count else None,
                actual_avg_ev_detour_distance_km=float(row['avg_ev_detour_distance_km']) if row['avg_ev_detour_distance_km'] else None,
                legacy_detour_negative_count=int(float(row['legacy_detour_negative_count'])),
                legacy_detour_negative_total_km=float(row['legacy_detour_negative_total_km'])))
        legacy = [r['legacy_avg_ev_detour_distance_km'] for r in cell if r['legacy_avg_ev_detour_distance_km'] is not None]
        actual = [r['actual_avg_ev_detour_distance_km'] for r in cell if r['actual_avg_ev_detour_distance_km'] is not None]
        if not math.isclose(statistics.fmean(float(r['legacy_ev_detour_total_km']) for r in rows),
                            s['legacy_ev_detour_total_km'],rel_tol=0,abs_tol=1e-8): raise ValueError('Wrong saved legacy total')
        if actual and not math.isclose(statistics.fmean(actual),s['avg_ev_detour_distance_km'],rel_tol=0,abs_tol=1e-8):
            raise ValueError('Wrong current metric mean')
        summaries.append(dict(**c,scenarios=100,valid_scenarios=len(legacy),
            legacy_avg_ev_detour_distance_km=statistics.fmean(legacy) if legacy else None,
            legacy_std_across_scenarios=statistics.pstdev(legacy) if legacy else None,
            actual_avg_ev_detour_distance_km=statistics.fmean(actual) if actual else None,
            legacy_negative_ev_count=sum(r['legacy_detour_negative_count'] for r in cell),
            legacy_negative_total_km=sum(r['legacy_detour_negative_total_km'] for r in cell)))
        scenes.extend(cell)
        for name in ('scenarios.csv','summary.json','manifest.json','completed.json'):
            p=d/name; inputs[str(p.relative_to(ROOT))]=sha(p)
    protected.update(inputs)
    destination = OUT/group; destination.mkdir(exist_ok=True)
    write_csv(destination/'summary.csv',summaries); write_csv(destination/'scenarios.csv',scenes)
    import matplotlib.pyplot as plt
    import numpy as np
    colors = ['#800080','#1f77b4','#e377c2','#7f7f7f','#2ca02c']
    markers = ['s','o','^','v','D']
    points = {}
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,
                         'figure.facecolor':'white','axes.facecolor':'white'}):
        fig,ax = plt.subplots(figsize=(8.5,5.3),layout='constrained')
        for i,value in enumerate(legend):
            ys = [next(r['legacy_avg_ev_detour_distance_km'] for r in summaries
                       if r[xkey]==x and str(r[skey])==value) for x in xs]
            points[value] = ys; numeric = [np.nan if y is None else y for y in ys]
            label = (f'Deviation={value} kwh' if group=='electricity' else
                     f'M={value}' if skey=='mcs' else f'Threshold={value} kWh')
            ax.plot(xs,numeric,color=colors[i],marker=markers[i],linestyle='-' if i==0 else '--',
                    markerfacecolor='white',linewidth=1.3,markersize=5,label=label,clip_on=False)
        ax.set_xlabel(xlabel); ax.set_ylabel('Average EV charging detour (km/matched EV, legacy)')
        ax.set_xticks(xs); ax.set_xlim(min(xs),max(xs)); ax.grid(linestyle='--',linewidth=.6,alpha=.3)
        ax.legend(frameon=False,fontsize=8.5)
        files={}; stem='ev_detour_distance_'+suffix+'_legacy'
        for ext in ('png','svg'):
            p=destination/(stem+'.'+ext); fig.savefig(p,dpi=300); files[p.name]=sha(p)
        plt.close(fig)
    write_json(destination/'manifest.json',dict(generated_at=now(),group=group,checkpoint_episode=880,
        source_group_directory=str(source.relative_to(ROOT)),case_count=len(cases),scenarios=len(scenes),
        x_values=xs,series=legend,values=points,inputs_sha256=inputs,files=files,plot_type='line',
        metric='legacy_avg_ev_detour_distance_km',
        formula='per-scene legacy_ev_detour_total_km / detour_ev_count, then equal mean of valid scenes',
        warning='legacy values retain initialization/track-index bias and negatives; no clipping or absolute value',
        original_actual_metric_figures_preserved=True,no_new_simulation=True,
        tables_sha256={p.name:sha(p) for p in (destination/'summary.csv',destination/'scenarios.csv')}))
    print('LEGACY_OURS_PLOT_COMPLETE '+group+' '+str(len(cases))+' cells',flush=True)


def main():
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'_matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    protected={}
    # Protect all original files in each view, including the new-metric PNGs.
    for group in SPECS:
        for p in (BASE/group).iterdir():
            if p.is_file(): protected[str(p.relative_to(ROOT))]=sha(p)
    for group in SPECS: render(group,protected)
    if any(sha(ROOT/p)!=digest for p,digest in protected.items()): raise ValueError('Original result changed')
    write_json(OUT/'completed.json',dict(finished_at=now(),groups=list(SPECS),figures=4,image_files=8,
        original_inputs_and_figures_unchanged=True,protected_sha256=protected,
        plotting_source_sha256=sha(__file__),no_new_simulation=True))


if __name__=='__main__': main()
