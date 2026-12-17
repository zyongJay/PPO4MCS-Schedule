"""Eight-policy EV-scale lines; CPU EV700 references remain explicitly identified."""
import json
import math
import os
import statistics
import sys

sys.dont_write_bytecode = True
from experiment import HERE,ROOT,RUN,MODELS,EVS,RULES,case,cases,output,completed
from protocol import PLOTS,SEEDS,METRIC_VERSION,read_csv,write_csv,write_json,sha,now


def union(rows):
    fields = dict.fromkeys(k for r in rows for k in r)
    return [{k:r.get(k) for k in fields} for r in rows]


def main():
    tables,figures = HERE/'tables',HERE/'figures'
    tables.mkdir(exist_ok=True); figures.mkdir(exist_ok=True)
    xs = (*EVS,700)
    all_cases = [case(model=m,ev=n,mcs=40) for n in xs for m in MODELS]
    records,scenes,compact,inputs,paired,cell_dirs = [],[],[],{},{},[]
    for c in all_cases:
        if not completed(c): raise ValueError('Incomplete case')
        d = output(c); s = json.loads((d/'summary.json').read_text())
        manifest = json.loads((d/'manifest.json').read_text()); rows = read_csv(d/'scenarios.csv')
        if s['case']!=c: raise ValueError('Wrong summary case')
        identities = [(r['initial_world_sha256'],r['exogenous_sha256']) for r in rows]
        if c['ev'] in paired and paired[c['ev']]!=identities: raise ValueError('Models are not paired')
        paired[c['ev']] = identities
        expected_device = 'cpu' if c['ev']==700 or c['model'] in RULES else 'cuda:0'
        if manifest['device']!=expected_device: raise ValueError('Wrong inference device')
        if any((int(r['num_ev']),int(r['num_mcs']),int(r['num_fcs']),int(r['steps']))!=(c['ev'],40,5,200)
               or r['model']!=c['model'] for r in rows): raise ValueError('Wrong scene protocol')
        for metric in PLOTS:
            values = [float(r[metric]) for r in rows if r[metric] not in ('',None)]
            if len(values)!=s[metric+'_valid_scenarios']: raise ValueError('Wrong valid count')
            if values and not math.isclose(statistics.fmean(values),s[metric],abs_tol=1e-8,rel_tol=0):
                raise ValueError('Wrong metric mean')
        for r in rows:
            r['avg_mcs_movement_cost'] = float(r['mcs_cost'])/40
            r['inference_device'] = expected_device
            r['reused_reference'] = c['ev']==700
        s.update(avg_mcs_movement_cost=statistics.fmean(r['avg_mcs_movement_cost'] for r in rows),
                 inference_device=expected_device,reused_reference=c['ev']==700)
        records.append(s); scenes.extend(rows)
        compact.append(dict(model=c['model'],num_ev=c['ev'],num_mcs=40,num_fcs=5,scenarios=100,
            inference_device=expected_device,reused_reference=c['ev']==700,
            checkpoint_episode=rows[0]['checkpoint_episode'],**{k:s[k] for k in PLOTS},
            avg_mcs_movement_cost=s['avg_mcs_movement_cost'],
            mcs_ev_charging_net_profit=s['mcs_ev_charging_net_profit'],fcs_ev_charging_profit=s['fcs_ev_charging_profit']))
        cell_dirs.append(dict(model=c['model'],ev=c['ev'],directory=str(d.relative_to(ROOT)),
                              device=expected_device,reused_reference=c['ev']==700))
        for name in ('scenarios.csv','summary.json','manifest.json','completed.json'):
            inputs[str((d/name).relative_to(ROOT))] = sha(d/name)
    write_json(tables/'combined_summary.json',records)
    write_csv(tables/'combined_summary.csv',union([{**s['case'],**{k:v for k,v in s.items() if k!='case'}} for s in records]))
    write_csv(tables/'all_scenarios.csv',union(scenes)); write_csv(tables/'comparison_data.csv',compact)
    os.environ.setdefault('MPLCONFIGDIR',str(RUN/'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics = {('avg_mcs_movement_cost' if m=='mcs_cost' else m):
        (stem,'Average MCS movement cost (CNY/MCS)' if m=='mcs_cost' else ylabel)
        for m,(stem,ylabel) in PLOTS.items()}
    colors = ['#800080','#1f77b4','#e377c2','#7f7f7f','#2ca02c','#ff7f0e','#8c564b','#17becf']
    markers = ['s','o','^','v','D','P','X','h']; plots = {}
    lookup = {(r['case']['model'],r['case']['ev']):r for r in records}
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':'white','axes.facecolor':'white'}):
        for metric,(stem,ylabel) in metrics.items():
            fig,ax = plt.subplots(figsize=(9,5.5),layout='constrained'); points = {}
            for i,m in enumerate(MODELS):
                ys = [lookup[m,n][metric] for n in xs]; points[m] = ys
                ax.plot(xs,[float('nan') if y is None else y for y in ys],color=colors[i],marker=markers[i],
                    linestyle='-' if i==0 else '--',markerfacecolor='white',label=m,linewidth=1.8 if i==0 else 1.3)
            ax.set_xlabel('Number of EVs'); ax.set_ylabel(ylabel); ax.set_xticks(xs)
            ax.grid(linestyle='--',alpha=.3); ax.legend(frameon=False,ncol=2,fontsize=8.5)
            ax.set_title('MCS=40, FCS=5')
            if metric=='charge_success_rate': ax.set_ylim(top=1.)
            files = {}
            for ext in ('png','svg'):
                p=figures/(stem+'_vs_evs.'+ext); fig.savefig(p,dpi=300); files[p.name]=sha(p)
            plt.close(fig); plots[metric]=dict(values_by_model=points,files=files)
    if any(sha(ROOT/p)!=v for p,v in inputs.items()): raise ValueError('Raw result data changed')
    write_json(HERE/'results_manifest.json',dict(generated_at=now(),metric_version=METRIC_VERSION,
        models=MODELS,ev_counts=xs,num_mcs=40,num_fcs=5,seeds=SEEDS,scenarios_per_cell=100,
        new_gpu_EV_counts=EVS,reused_cpu_EV_counts=[700],rule_and_simulator_device='cpu',
        paired_scenes=True,inputs_sha256=inputs,case_directories=cell_dirs,metrics=plots,
        plotted_mcs_cost='fleet total/40; original total retained',
        profit_parts_saved=['mcs_ev_charging_net_profit','fcs_ev_charging_profit'],
        tables_sha256={p.name:sha(p) for p in tables.iterdir() if p.is_file()},
        original_EV700_results_unchanged=True,no_training=True))
    print('EIGHT_POLICY_EV_SCALE_SUMMARIES_COMPLETE',flush=True)


if __name__=='__main__': main()
