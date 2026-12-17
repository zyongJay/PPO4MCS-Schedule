"""Eight-model-KPI lines and the four paired-factor OURS views, from saved data."""
import argparse
import json
import math
import os
import subprocess
import sys

sys.dont_write_bytecode = True
from protocol import (CODE, EXT, OURS, MODELS, EVS, MCSS, MEANS, STDS, WAITS,
                      THRESHOLDS, PLOTS, SEEDS, views, folder, write_json,
                      write_csv, read_csv, now, sha, METRIC_VERSION)


def load(c):
    d = folder(c)
    completion = json.loads((d / 'completed.json').read_text())
    summary = json.loads((d / 'summary.json').read_text())
    manifest = json.loads((d / 'manifest.json').read_text())
    if completion.get('metric_version') != METRIC_VERSION or manifest.get('metric_version') != METRIC_VERSION:
        raise ValueError('Different plot metric version')
    rows = read_csv(d / 'scenarios.csv')
    if completion['case'] != c or summary['case'] != c or len(rows) != 100:
        raise ValueError('Wrong plot input cell')
    if [int(r['scenario_seed']) for r in rows] != SEEDS:
        raise ValueError('Different plot input seeds')
    for k in PLOTS:
        xs = [float(r[k]) for r in rows if r[k] not in ('', None)]
        if len(xs) != summary[k + '_valid_scenarios']:
            raise ValueError('Invalid metric sample count')
        if xs and not math.isclose(sum(xs)/len(xs), summary[k], rel_tol=0, abs_tol=1e-8):
            raise ValueError('Mean differs from raw data')
    return summary, rows, {str(p.relative_to(EXT)): sha(p) for p in
                           (d / 'scenarios.csv', d / 'summary.json', d / 'manifest.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=tuple(views()), required=True)
    group = parser.parse_args().group
    if group=='models':
        # Keep current policy selection, per-MCS costs, and canonical filenames
        # in one place; never regenerate the obsolete models_* image aliases.
        subprocess.run([sys.executable,'-B',str(EXT/'comparison_among_models/plot_results.py')],check=True)
        return
    cases = views()[group]
    out = EXT / 'comparison_among_models' if group == 'models' else OURS / 'metrics_v2' / group
    out.mkdir(parents=True, exist_ok=True)
    records, all_rows, inputs = [], [], {}
    for c in cases:
        summary, rows, fingerprint = load(c)
        records.append(summary); all_rows.extend(rows); inputs.update(fingerprint)
    write_json(out / f'{group}_combined_summary.json', records)
    flat = [{**s['case'], **{k:v for k,v in s.items() if k != 'case'}} for s in records]
    write_csv(out / f'{group}_combined_summary.csv', flat)
    write_csv(out / f'{group}_all_scenarios.csv', all_rows)
    # Same physical/exogenous scene for all models at each EV count; and same
    # trajectories/positions across energy/threshold/wait interventions.
    paired = {}
    for c in cases:
        rows = read_csv(folder(c) / 'scenarios.csv')
        pair_key = (c['ev'], c['mcs'])
        identities = [r['exogenous_sha256'] for r in rows]
        if pair_key in paired and paired[pair_key] != identities:
            raise ValueError('Exogenous scenarios are not paired')
        paired[pair_key] = identities
    os.environ.setdefault('MPLCONFIGDIR', str(CODE / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FormatStrFormatter
    if group == 'models':
        xs, series, xkey, skey, xlabel = EVS, MODELS, 'ev', 'model', 'Number of EVs'
    elif group == 'scale':
        xs, series, xkey, skey, xlabel = EVS, MCSS, 'ev', 'mcs', 'Number of EVs'
    elif group == 'waiting':
        xs, series, xkey, skey, xlabel = WAITS, MCSS, 'wait', 'mcs', 'Maximum charging delay(min)'
    elif group == 'electricity':
        xs, series, xkey, skey, xlabel = MEANS, STDS, 'mean', 'std', 'Average residual electricity of EVs(kwh)'
    else:
        xs, series, xkey, skey, xlabel = MEANS, THRESHOLDS, 'mean', 'low', 'Average residual electricity of EVs(kwh)'
    chosen = PLOTS if group in ('models', 'electricity') else {k:v for k,v in PLOTS.items()
                if k != 'avg_mcs_ev_charging_revenue'}
    colors = ['#800080', '#1f77b4', '#e377c2', '#7f7f7f', '#2ca02c', '#ff7f0e', '#8c564b']
    markers = ['s', 'o', '^', 'v', 'D', 'P', 'X']
    hatches = ['////', '\\\\', 'xxxx', '----', '||||']
    plots = {}
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white'}):
        for metric, (stem, ylabel) in chosen.items():
            fig, ax = plt.subplots(figsize=(8.5, 5.3), layout='constrained')
            points = {}
            for i, value in enumerate(series):
                ys = [next(r[metric] for r in records if r['case'][xkey] == x and r['case'][skey] == value) for x in xs]
                points[str(value)] = ys
                numeric = [np.nan if y is None else y for y in ys]
                if group == 'electricity':
                    positions = np.arange(len(xs)) + (i - 2) * .15
                    ax.bar(positions, numeric, width=.15, facecolor='white', edgecolor='#66523f',
                           hatch=hatches[i], label=f'Deviation={value} kwh')
                else:
                    label = str(value) if group == 'models' else f'M={value}' if skey == 'mcs' else f'Threshold={value} kWh'
                    ax.plot(xs, numeric, color=colors[i], marker=markers[i],
                            linestyle='-' if i == 0 else '--', markerfacecolor='white',
                            linewidth=1.8 if group == 'models' and i == 0 else 1.3,
                            markersize=5, label=label, clip_on=False)
            ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
            if group == 'electricity':
                ax.set_xticks(np.arange(len(xs)), [str(x) for x in xs])
                ax.set_xlim(-.55, len(xs) - .45)
                ymax = max((y for ys in points.values() for y in ys if y is not None), default=1)
                ax.set_ylim(top=max(.1, ymax*1.42))
            else:
                ax.set_xticks(xs); ax.set_xlim(min(xs), max(xs))
                ax.grid(True, axis='both', linestyle='--', linewidth=.6, alpha=.3)
            if metric == 'charge_success_rate':
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
                if group != 'electricity': ax.set_ylim(top=1.0)
            ax.legend(frameon=False, fontsize=8.5, ncol=2 if group == 'models' else 1)
            prefix = 'models_' if group == 'models' else ''
            suffix = 'vs_evs' if group in ('models', 'scale') else 'vs_maximum_charging_delay' if group == 'waiting' else 'vs_mean_electricity'
            files = {}
            for ext in ('png', 'svg'):
                p = out / f'{prefix}{stem}_{suffix}.{ext}'
                fig.savefig(p, dpi=300); files[p.name] = sha(p)
            plt.close(fig)
            plots[metric] = dict(values=points, files=files)
    if any(sha(EXT / p) != digest for p,digest in inputs.items()):
        raise ValueError('Plot input data changed')
    write_json(out / f'{group}_plots_manifest.json', dict(generated_at=now(),
        metric_version=METRIC_VERSION, group=group,
        inputs_sha256=inputs, metrics=plots, background='white',
        case_directories=[dict(series=str(c[skey]), x=c[xkey],
                               directory=str(folder(c).relative_to(EXT))) for c in cases],
        waiting_semantics='wait is last permitted matching time; timeout detected wait+5 minutes',
        paired_exogenous_scenarios=True, per_scene_equal_mean=True,
        plotting_source_sha256=sha(__file__),
        detour_denominator='matched EVs; includes reset matches, excludes unresolved/failed EVs',
        detour_definition='actual-position extra route via charger to next waypoint, captured at matching; legacy pricing unchanged',
        profit_parts_saved=['mcs_ev_charging_net_profit', 'fcs_ev_charging_profit']))
    print('PLOTS_COMPLETE ' + group + ' ' + str(out), flush=True)


if __name__ == '__main__':
    main()
