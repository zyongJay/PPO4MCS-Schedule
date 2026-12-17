"""Hatched grouped bars: five mean values and five deviation legends."""
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
from settings import (CODE, ROOT, MODEL, EPISODE, CHECKPOINT_SHA256, SEEDS,
                      MEANS, DEVIATIONS, X_LABEL, HATCHES, directory, now,
                      sha, read_csv, write_csv, write_json)

PLOTS = {
    'avg_mcs_ev_charging_revenue': ('avg_mcs_charging_revenue_vs_mean_electricity',
                                  'Average charging revenue of MCSs (CNY/MCS)'),
    'charge_success_rate': ('success_rate_vs_mean_electricity',
                            'Proportion of successfully charged EVs'),
    'total_ev_charging_net_profit': ('fcs_mcs_net_profit_vs_mean_electricity',
                                     'Total net profit of FCSs and MCSs (CNY)'),
    'avg_ev_charging_delay_min': ('ev_waiting_time_vs_mean_electricity',
                                  'Average EV waiting time (min)'),
    'avg_mcs_idle_time_min': ('mcs_idle_time_vs_mean_electricity',
                              'Average MCS idle time (min)'),
    'avg_fcs_idle_time_min': ('fcs_idle_time_vs_mean_electricity',
                              'Average FCS idle time (min)'),
    'mcs_cost': ('mcs_cost_vs_mean_electricity', 'Total MCS movement cost (CNY)'),
}


def main():
    summaries, all_rows, inputs = [], [], {}
    paired = json.loads((CODE / 'paired_scenes.json').read_text())
    expected_ids = [dict(scenario_seed=r['scenario_seed'], exogenous_sha256=r['exogenous_sha256'],
                         paired_standard_normal_samples=True) for r in paired]
    for mean in MEANS:
        for deviation in DEVIATIONS:
            folder = directory(mean, deviation)
            if not (folder / 'completed.json').is_file():
                raise ValueError('Incomplete cell: ' + str(folder))
            manifest = json.loads((folder / 'manifest.json').read_text())
            summary = json.loads((folder / 'summary.json').read_text())
            rows = read_csv(folder / 'scenarios.csv')
            if (manifest['checkpoint_sha256'], summary['checkpoint_episode'],
                summary['scenarios'], summary['num_ev'], summary['num_mcs'], summary['num_fcs'],
                summary['ev_energy_mean_kwh'], summary['ev_energy_std_kwh']) != (
                    CHECKPOINT_SHA256, EPISODE, 100, 300, 10, 5, mean, deviation):
                raise ValueError('Mixed checkpoint or scenario parameters')
            if [int(row['scenario_seed']) for row in rows] != SEEDS or any(
                    int(row['steps']) != 200 or int(row['checkpoint_episode']) != EPISODE for row in rows):
                raise ValueError('Wrong per-scene contract')
            if json.loads((folder / 'scene_identities.json').read_text()) != expected_ids:
                raise ValueError('Different exogenous scenes across mean/deviation cells')
            for metric in PLOTS:
                values = [float(row[metric]) for row in rows if row[metric] not in ('', None)]
                if summary[metric + '_valid_scenarios'] != len(values):
                    raise ValueError('Wrong valid-scenario count')
                if (values and not math.isclose(summary[metric], statistics.fmean(values), rel_tol=0, abs_tol=1e-8)) or (not values and summary[metric] is not None):
                    raise ValueError('Plot/table metric mismatch: ' + metric)
            summaries.append(summary)
            all_rows.extend(rows)
            for name in ('summary.json', 'scenarios.csv', 'manifest.json', 'completed.json', 'scene_identities.json'):
                p = folder / name
                inputs[str(p.relative_to(CODE))] = sha(p)
    write_csv(CODE / 'combined_summary.csv', summaries)
    write_json(CODE / 'combined_summary.json', summaries)
    write_csv(CODE / 'all_scenarios.csv', all_rows)
    os.environ.setdefault('MPLCONFIGDIR', str(CODE / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FormatStrFormatter
    outputs = {}
    with plt.rc_context({'font.family': 'DejaVu Serif', 'font.size': 11,
                         'hatch.linewidth': .8, 'axes.edgecolor': '#5c4938',
                         'xtick.color': '#5c4938', 'ytick.color': '#5c4938',
                         'text.color': '#5c4938', 'axes.labelcolor': '#5c4938'}):
        for metric, (stem, ylabel) in PLOTS.items():
            fig, ax = plt.subplots(figsize=(8.6, 5.7), layout='constrained')
            fig.patch.set_facecolor('white')
            ax.set_facecolor('white')
            x, width, points = np.arange(len(MEANS)), .15, {}
            for index, deviation in enumerate(DEVIATIONS):
                values = [next(s[metric] for s in summaries if s['ev_energy_mean_kwh'] == mean
                               and s['ev_energy_std_kwh'] == deviation) for mean in MEANS]
                points[str(deviation)] = values
                ax.bar(x + (index - 2) * width,
                       [np.nan if v is None else v for v in values], width=width, linewidth=1,
                       edgecolor='#66523f', facecolor='white', hatch=HATCHES[deviation],
                       label=f'Deviation={deviation} kwh')
            ax.set_xticks(x, [str(mean) for mean in MEANS])
            ax.set_xlabel(X_LABEL)
            ax.set_ylabel(ylabel)
            ax.set_xlim(-.55, len(MEANS) - .45)
            maximum = max((v for values in points.values() for v in values if v is not None), default=0.)
            ax.set_ylim(bottom=min(0., ax.get_ylim()[0]), top=max(maximum * 1.42, .1))
            if metric == 'charge_success_rate':
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            ax.tick_params(direction='in', top=True, right=True)
            ax.legend(loc='upper right', frameon=False, fontsize=10,
                      handleheight=1.7, handlelength=2.5)
            files = {}
            for extension in ('png', 'svg'):
                p = CODE / f'{stem}.{extension}'
                fig.savefig(p, dpi=300)
                files[p.name] = sha(p)
            plt.close(fig)
            outputs[metric] = dict(values_by_deviation=points, files=files, ylabel=ylabel)
            print('PLOT_COMPLETE ' + stem, flush=True)
    if any(sha(CODE / p) != digest for p, digest in inputs.items()):
        raise ValueError('Input results changed during plotting')
    write_json(CODE / 'plots_manifest.json', dict(generated_at=now(), model=MODEL,
        checkpoint_episode=EPISODE, checkpoint_sha256=CHECKPOINT_SHA256,
        x_label=X_LABEL, mean_values=MEANS, deviation_values=DEVIATIONS,
        legend='Deviation=<standard deviation> kwh', hatches=HATCHES,
        reference_style='hatched grouped bars, white background, serif font',
        aggregation='equal mean of100 scenarios; population std saved in tables',
        avg_mcs_revenue_definition='EV payments to MCS /10; gross service revenue, NOT net profit',
        x_semantics='configured normal mean, not realized finite-sample mean',
        image_formats=['png', 'svg'], metrics=outputs, input_sha256=inputs))
    report = ['# Best880 EV initial-energy sensitivity', '',
        'EV300 / MCS10 / FCS5;100 fixed scenes4100–4199;200steps; CPU argmax.',
        'Mean/std are normal-distribution parameters; realized initial statistics are saved separately.', '',
        '|Mean/kWh|Std/kWh|Success/%|Net profit/CNY|EV wait/min|MCS revenue/CNY per MCS|',
        '|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        success = 'NA' if s['charge_success_rate'] is None else f'{100*s["charge_success_rate"]:.4f}'
        delay = 'NA' if s['avg_ev_charging_delay_min'] is None else f'{s["avg_ev_charging_delay_min"]:.4f}'
        report.append(f'|{s["ev_energy_mean_kwh"]}|{s["ev_energy_std_kwh"]}|'
            f'{success}|{s["total_ev_charging_net_profit"]:.2f}|'
            f'{delay}|{s["avg_mcs_ev_charging_revenue"]:.2f}|')
    (CODE / 'REPORT.md').write_text('\n'.join(report) + '\n')


if __name__ == '__main__':
    main()
