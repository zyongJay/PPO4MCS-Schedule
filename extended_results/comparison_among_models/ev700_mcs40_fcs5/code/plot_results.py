"""One fixed-scale comparison: eight model-wise figures and complete tables."""
import json
import math
import os
import statistics
import sys

sys.dont_write_bytecode = True
from experiment import HERE, ROOT, RUN, MODELS, SEEDS, cases, output, completed
from protocol import PLOTS, METRIC_VERSION, read_csv, write_csv, write_json, now, sha


def union(rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    return [{k:row.get(k) for k in keys} for row in rows]


def main():
    tables = HERE/'tables'; figures = HERE/'figures'
    tables.mkdir(exist_ok=True); figures.mkdir(exist_ok=True)
    summaries, scenes, compact, fingerprints, identity = [],[],[],{},None
    for c in cases():
        if not completed(c): raise ValueError('Incomplete model: '+c['model'])
        d = output(c); summary = json.loads((d/'summary.json').read_text())
        rows = read_csv(d/'scenarios.csv')
        if summary['case'] != c: raise ValueError('Wrong summary case')
        pairs = [(r['initial_world_sha256'],r['exogenous_sha256']) for r in rows]
        if identity is not None and identity != pairs: raise ValueError('Unpaired model scenes')
        identity = pairs
        if any((int(r['num_ev']),int(r['num_mcs']),int(r['num_fcs']),int(r['steps'])) != (700,40,5,200)
               for r in rows): raise ValueError('Wrong simulation scale')
        for metric in PLOTS:
            values = [float(r[metric]) for r in rows if r[metric] not in ('',None)]
            if len(values) != summary[metric+'_valid_scenarios']:
                raise ValueError('Wrong valid scene count')
            if values and not math.isclose(statistics.fmean(values),summary[metric],rel_tol=0,abs_tol=1e-8):
                raise ValueError('Scene/summary mismatch')
        for r in rows: r['avg_mcs_movement_cost'] = float(r['mcs_cost'])/40
        summary['avg_mcs_movement_cost'] = statistics.fmean(r['avg_mcs_movement_cost'] for r in rows)
        summaries.append(summary); scenes.extend(rows)
        compact.append(dict(model=c['model'],num_ev=700,num_mcs=40,num_fcs=5,scenarios=100,
            checkpoint_episode=rows[0]['checkpoint_episode'], **{m:summary[m] for m in PLOTS},
            avg_mcs_movement_cost=summary['avg_mcs_movement_cost'],
            mcs_ev_charging_net_profit=summary['mcs_ev_charging_net_profit'],
            fcs_ev_charging_profit=summary['fcs_ev_charging_profit']))
        for name in ('scenarios.csv','summary.json','manifest.json','completed.json'):
            fingerprints[str((d/name).relative_to(HERE))] = sha(d/name)
    write_json(tables/'combined_summary.json',summaries)
    write_csv(tables/'combined_summary.csv',union([{**s['case'],**{k:v for k,v in s.items() if k!='case'}} for s in summaries]))
    write_csv(tables/'all_scenarios.csv',union(scenes))
    write_csv(tables/'comparison_data.csv',compact)
    os.environ.setdefault('MPLCONFIGDIR',str(RUN/'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics = {('avg_mcs_movement_cost' if m=='mcs_cost' else m):
        (stem,'Average MCS movement cost (CNY/MCS)' if m=='mcs_cost' else ylabel)
        for m,(stem,ylabel) in PLOTS.items()}
    colors = ['#800080','#1f77b4','#e377c2','#7f7f7f','#2ca02c','#ff7f0e','#8c564b']
    plots = {}
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,
                         'figure.facecolor':'white','axes.facecolor':'white'}):
        for metric,(stem,ylabel) in metrics.items():
            values = [r[metric] for r in compact]
            fig,ax = plt.subplots(figsize=(9,5.5),layout='constrained')
            ax.bar(range(7),[float('nan') if v is None else v for v in values],color=colors)
            ax.set_xticks(range(7),MODELS,rotation=25,ha='right')
            ax.set_ylabel(ylabel); ax.set_title('EV=700, MCS=40, FCS=5')
            ax.grid(axis='y',linestyle='--',alpha=.3); ax.set_axisbelow(True)
            if metric == 'charge_success_rate': ax.set_ylim(0,1)
            files = {}
            for extension in ('png','svg'):
                p = figures/(stem+'.'+extension); fig.savefig(p,dpi=300); files[p.name]=sha(p)
            plt.close(fig)
            plots[metric] = dict(values_by_model=dict(zip(MODELS,values)),files=files)
    if any(sha(HERE/p) != v for p,v in fingerprints.items()): raise ValueError('Cell data changed')
    write_json(HERE/'results_manifest.json',dict(generated_at=now(),metric_version=METRIC_VERSION,
        num_ev=700,num_mcs=40,num_fcs=5,models=MODELS,seeds=SEEDS,max_steps=200,
        scenarios_per_model=100,paired_initial_worlds=True,inputs_sha256=fingerprints,metrics=plots,
        plotted_mcs_cost='per scene fleet-total divided by actual40 MCS; total retained in tables',
        profit_parts_saved=['mcs_ev_charging_net_profit','fcs_ev_charging_profit'],
        tables_sha256={p.name:sha(p) for p in tables.glob('*') if p.is_file()},
        no_training=True,only_this_directory_updated=True))
    print('ISOLATED_COMPARISON_TABLES_AND_8_FIGURES_COMPLETE',flush=True)


if __name__ == '__main__': main()
