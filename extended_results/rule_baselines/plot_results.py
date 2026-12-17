"""Reusable rule-baseline figures: same six metrics/styles, PNG and SVG only."""
import argparse
import json
import math
import os
import statistics
import sys

sys.dont_write_bytecode=True
from protocol import (CODE,ROOT,SEEDS,MCS_COUNTS,EV_COUNTS,POLICIES,STYLES,PLOTS,
                      output,cell,read_csv,write_csv,write_json,sha,now)


def render(policy):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter,MultipleLocator
    summaries=[]; cells={}; inputs={}
    for mcss in MCS_COUNTS:
        for evs in EV_COUNTS:
            folder=cell(policy,mcss,evs)
            summary=json.loads((folder/'summary.json').read_text())
            done=json.loads((folder/'completed.json').read_text())
            rows=read_csv(folder/'scenarios.csv')
            if (summary['policy'],summary['num_mcs'],summary['num_ev'],done['scenarios'])!=(POLICIES[policy],mcss,evs,100):
                raise ValueError('Wrong scale result')
            if [int(r['scenario_seed']) for r in rows]!=SEEDS: raise ValueError('Wrong seeds')
            for key in PLOTS:
                if not math.isclose(summary[key],statistics.fmean(float(r[key]) for r in rows),rel_tol=0,abs_tol=1e-9):
                    raise ValueError('Mean metric mismatch')
            cells[mcss,evs]=summary; summaries.append(summary)
            for name in ('summary.json','scenarios.csv','completed.json'):
                path=folder/name; inputs[str(path.relative_to(ROOT))]=sha(path)
    figures={}
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False}):
        for key,(stem,label) in PLOTS.items():
            fig,ax=plt.subplots(figsize=(7.4,4.8),layout='constrained')
            values={}
            for mcss in MCS_COUNTS:
                points=[cells[mcss,evs][key] for evs in EV_COUNTS]; values[str(mcss)]=points
                style=STYLES[mcss]
                ax.plot(EV_COUNTS,points,**style,linewidth=1.5,markersize=6.5,
                        markerfacecolor='white',markeredgecolor=style['color'],
                        markeredgewidth=1.3,label=f'M={mcss}')
            ax.set_xlabel('Number of EVs'); ax.set_ylabel(label); ax.set_xticks(EV_COUNTS)
            if key=='charge_success_rate':
                ax.yaxis.set_major_locator(MultipleLocator(.05))
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.grid(axis='y',alpha=.2,linewidth=.6); ax.legend(frameon=False,handlelength=2.8,loc='best')
            files={}
            for extension in ('png','svg'):
                path=output(policy)/f'{stem}.{extension}'; fig.savefig(path,dpi=300)
                files[path.name]=sha(path)
            plt.close(fig); figures[key]=dict(values_by_mcs=values,files=files)
    for relative,digest in inputs.items():
        if sha(ROOT/relative)!=digest: raise ValueError('Results changed while plotting')
    write_csv(output(policy)/'combined_summary.csv',summaries)
    write_json(output(policy)/'combined_summary.json',summaries)
    write_json(output(policy)/'plots_manifest.json',dict(generated_at=now(),policy=POLICIES[policy],
        image_formats=['png','svg'],styles=STYLES,metrics=figures,input_sha256=inputs,
        aggregation='equal arithmetic mean of100 per-scene metrics'))
    report=[f'# {POLICIES[policy]}: cross-size evaluation','',
        'FCS=5, seeds4100–4199,200steps/scene;100 scenes per cell. No training/reward/neural forward.',
        'All initial physical states match the corresponding XOR-Attention reference, scene by scene.',
        'Success means matched/(matched+failed); unresolved EVs are excluded. All metrics use equal scene means.',
        'Net profit excludes FCS-to-MCS recharge income and deducts nonservice mobility; MCS cost is not deducted again.','',
        '|MCS|EV|Success/%|Net profit|EV wait/min|MCS idle/min|FCS idle/min|MCS cost|',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        report.append(f'|{s["num_mcs"]}|{s["num_ev"]}|{100*s["charge_success_rate"]:.4f}|'
            f'{s["total_ev_charging_net_profit"]:.2f}|{s["avg_ev_charging_delay_min"]:.4f}|'
            f'{s["avg_mcs_idle_time_min"]:.2f}|{s["avg_fcs_idle_time_min"]:.2f}|{s["mcs_cost"]:.2f}|')
    (output(policy)/'REPORT.md').write_text('\n'.join(report)+'\n')
    print('PLOTS_COMPLETE '+POLICIES[policy],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',choices=POLICIES,required=True)
    args=parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR',str(CODE/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    render(args.policy)


if __name__=='__main__': main()
