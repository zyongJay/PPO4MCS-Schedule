"""Plot the completed 4-threshold by 8-energy-mean grid from saved scenes."""
import json
import os
import statistics

from experiment import RUN, VIEW, MEANS, THRESHOLDS, all_cases, old_cases, output, completed
from protocol import SEEDS, read_csv, write_csv, write_json, now, sha

METRICS = {
    'charge_success_rate': ('success_rate', 'Proportion of successfully charged EVs'),
    'total_ev_charging_net_profit': ('fcs_mcs_net_profit', 'Total net profit of FCSs and MCSs (CNY)'),
    'avg_fcs_idle_time_min': ('fcs_idle_time', 'Average FCS idle time (min)'),
    'avg_mcs_idle_time_min': ('mcs_idle_time', 'Average MCS idle time (min)'),
    'avg_mcs_movement_cost': ('mcs_cost', 'Average MCS movement cost (CNY/MCS)'),
    'avg_mcs_ev_charging_revenue': ('avg_mcs_charging_revenue', 'Average MCS charging sales revenue (CNY/MCS)'),
    'avg_ev_detour_distance_km': ('ev_detour_distance', 'Average EV charging detour (km/matched EV)'),
    'avg_ev_charging_delay_min': ('ev_waiting_time', 'Average EV matching wait (min)'),
}


def union(rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    return [{k: row.get(k) for k in fields} for row in rows]


def main():
    out = VIEW / 'expanded_grid'
    out.mkdir(exist_ok=True)
    summaries, scenes, inputs = [], [], {}
    identities = None
    for c in all_cases():
        if not completed(c):
            raise ValueError('Incomplete grid cell')
        d = output(c); rows = read_csv(d / 'scenarios.csv')
        assert [int(r['scenario_seed']) for r in rows] == SEEDS
        exogenous = [r['exogenous_sha256'] for r in rows]
        if identities is not None:
            assert exogenous == identities, 'Trajectories or placements differ across grid'
        identities = exogenous
        reused = c in old_cases()
        for row in rows:
            assert (int(row['num_ev']), int(row['num_mcs']), int(row['num_fcs']), int(row['steps'])) == (300, 10, 5, 200)
            assert int(row['ev_energy_mean_kwh']) == c['mean'] and int(row['low_power_threshold_kwh']) == c['low']
            row['avg_mcs_movement_cost'] = float(row['mcs_cost']) / 10
            n = float(row['detour_ev_count'])
            row['legacy_avg_ev_detour_distance_km'] = float(row['legacy_ev_detour_total_km']) / n if n else None
            row['reused_previous_cell'] = reused
        summary = dict(model='XORSGAT', mean=c['mean'], threshold=c['low'], std=16,
                       ev=300, mcs=10, fcs=5, scenarios=100, reused_previous_cell=reused)
        for metric in (*METRICS, 'legacy_avg_ev_detour_distance_km',
                       'initial_energy_mean_kwh', 'initial_energy_std_kwh',
                       'mcs_ev_charging_net_profit', 'fcs_ev_charging_profit'):
            values = [float(r[metric]) for r in rows if r[metric] not in ('', None)]
            summary[metric] = statistics.fmean(values) if values else None
        summaries.append(summary); scenes.extend(rows)
        for name in ('scenarios.csv', 'summary.json', 'manifest.json', 'completed.json'):
            inputs[str(d / name)] = sha(d / name)
    write_csv(out / 'energy_threshold_combined_summary.csv', summaries)
    write_json(out / 'energy_threshold_combined_summary.json', summaries)
    write_csv(out / 'energy_threshold_new_summary.csv', [r for r in summaries if not r['reused_previous_cell']])
    write_csv(out / 'energy_threshold_all_scenarios.csv', union(scenes))
    os.environ.setdefault('MPLCONFIGDIR', str(RUN / 'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    lookup = {(r['mean'], r['threshold']): r for r in summaries}
    colors = ['#800080', '#1f77b4', '#e377c2', '#7f7f7f']
    markers = ['s', 'o', '^', 'v']
    plots = {}
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white'}):
        for metric, (stem, ylabel) in METRICS.items():
            fig, ax = plt.subplots(figsize=(8.5, 5.3), layout='constrained')
            for i, threshold in enumerate(THRESHOLDS):
                values = [lookup[mean, threshold][metric] for mean in MEANS]
                ax.plot(MEANS, [float('nan') if x is None else x for x in values],
                    color=colors[i], marker=markers[i], linestyle='-' if i == 0 else '--',
                    markerfacecolor='white', linewidth=1.3, markersize=5,
                    label=f'Threshold={threshold} kWh', clip_on=False)
            ax.set_xlabel('Average residual electricity of EVs(kwh)')
            ax.set_ylabel(ylabel); ax.set_xticks(MEANS); ax.set_xlim(min(MEANS), max(MEANS))
            ax.grid(True, axis='both', linestyle='--', linewidth=.6, alpha=.3)
            ax.legend(frameon=False, fontsize=8.5)
            if metric == 'charge_success_rate':
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f')); ax.set_ylim(top=1.)
            files = {}
            for suffix in ('png', 'svg'):
                p = out / f'{stem}_vs_mean_electricity.{suffix}'
                fig.savefig(p, dpi=300); files[p.name] = sha(p)
            plt.close(fig); plots[metric] = files
    assert all(sha(p) == h for p, h in inputs.items())
    write_json(out / 'energy_threshold_plots_manifest.json', dict(generated_at=now(),
        means=MEANS, thresholds=THRESHOLDS, cells=32, scenarios=3200,
        new_cells=17, reused_cells=15, seeds=SEEDS, device='cpu',
        environment='legacy_before_reset_fix', checkpoint_episode=880,
        paired_exogenous_scenarios=True, actual_and_legacy_detours_saved=True,
        inputs_sha256=inputs, plots=plots, original_cell_results_unchanged=True))
    print('EXPANDED_THRESHOLD_ENERGY_GRID_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
