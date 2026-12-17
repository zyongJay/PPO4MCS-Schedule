"""Plot the five saved business KPIs, without rerunning or changing tests."""
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
from protocol import (HERE, ROOT, EV_COUNTS, SEEDS, EPISODE, CHECKPOINT_SHA256,
                      directory, now, sha, write_json)
from plot_results import STYLES

METRICS = {
    'total_ev_charging_net_profit': {
        'stem': 'fcs_mcs_net_profit_vs_evs',
        'ylabel': 'Total net profit of FCSs and MCSs (CNY)',
        'definition': 'MCS EV service margin + FCS EV-only margin - MCS nonservice movement cost; excludes FCS-to-MCS recharge income',
    },
    'avg_ev_charging_delay_min': {
        'stem': 'ev_waiting_time_vs_evs',
        'ylabel': 'Average EV waiting time (min)',
        'definition': 'Mean wait_time_steps*5 over matched+failed EVs; excludes travel and charging time',
    },
    'avg_mcs_idle_time_min': {
        'stem': 'mcs_idle_time_vs_evs',
        'ylabel': 'Average MCS idle time (min)',
        'definition': 'Accumulated idle minutes averaged per MCS; includes quasi repositioning; excludes service/recharge/broken time',
    },
    'avg_fcs_idle_time_min': {
        'stem': 'fcs_idle_time_vs_evs',
        'ylabel': 'Average FCS idle time (min)',
        'definition': 'Accumulated fully-empty-station minutes averaged per FCS; all3 slots must be free',
    },
    'mcs_cost': {
        'stem': 'mcs_cost_vs_evs',
        'ylabel': 'Total MCS movement cost (CNY)',
        'definition': 'Actual fleet movement energy*RC_PRICE, including service rendezvous, repositioning and recharge travel; diagnostic only, do not subtract again from net profit',
    },
}


def load_results():
    data, fingerprints = {}, {}
    for mcss in STYLES:
        data[mcss] = {}
        for evs in EV_COUNTS:
            folder = directory(evs, mcss)
            for name in ('summary.json', 'scenarios.csv', 'completed.json', 'manifest.json'):
                path = folder / name
                fingerprints[str(path.relative_to(ROOT))] = sha(path)
            summary = json.loads((folder / 'summary.json').read_text())
            done = json.loads((folder / 'completed.json').read_text())
            manifest = json.loads((folder / 'manifest.json').read_text())
            if manifest['checkpoint_sha256'] != CHECKPOINT_SHA256:
                raise ValueError('Wrong checkpoint hash')
            if (summary['num_fcs'], summary['num_mcs'], summary['num_ev'], summary['scenarios'],
                summary['checkpoint_kind'], summary['checkpoint_episode'], done['scenarios']) != (
                    5, mcss, evs, 100, 'best', EPISODE, 100):
                raise ValueError('Wrong result contract: ' + str(folder))
            with (folder / 'scenarios.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            if [int(row['scenario_seed']) for row in rows] != SEEDS:
                raise ValueError('Wrong fixed scenes: ' + str(folder))
            for key in METRICS:
                value = float(summary[key])
                samples = [float(row[key]) for row in rows]
                if not math.isfinite(value) or not all(math.isfinite(x) for x in samples):
                    raise ValueError('Non-finite metric: ' + key)
                if not math.isclose(value, statistics.fmean(samples), rel_tol=0, abs_tol=1e-9):
                    raise ValueError('Scene-mean mismatch: ' + key)
            data[mcss][evs] = summary
    return data, fingerprints


def main():
    data, fingerprints = load_results()
    os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outputs = {}
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        for key, spec in METRICS.items():
            fig, ax = plt.subplots(figsize=(7.4, 4.8), layout='constrained')
            points = {}
            for mcss, style in STYLES.items():
                values = [float(data[mcss][evs][key]) for evs in EV_COUNTS]
                points[str(mcss)] = values
                ax.plot(EV_COUNTS, values, **style, linewidth=1.5, markersize=6.5,
                        markerfacecolor='white', markeredgecolor=style['color'],
                        markeredgewidth=1.3, label=f'M={mcss}')
            ax.set_xlabel('Number of EVs')
            ax.set_ylabel(spec['ylabel'])
            ax.set_xticks(EV_COUNTS)
            ax.set_xlim(min(EV_COUNTS), max(EV_COUNTS))
            ax.grid(True, axis='both', linestyle='--', alpha=.3, linewidth=.6)
            ax.legend(frameon=False, handlelength=2.8, loc='best')
            files = {}
            for extension in ('png', 'svg'):
                path = HERE / f'{spec["stem"]}.{extension}'
                fig.savefig(path, dpi=300)
                files[path.name] = sha(path)
            plt.close(fig)
            outputs[key] = dict(**spec, num_evs=EV_COUNTS, values_by_mcs=points, files=files)
            print('PLOT_COMPLETE ' + spec['stem'], flush=True)
    for relative, digest in fingerprints.items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Original test results changed during plotting: ' + relative)
    write_json(HERE / 'business_plots_manifest.json', dict(
        generated_at=now(), checkpoint_kind='best', checkpoint_episode=EPISODE,
        checkpoint_sha256=CHECKPOINT_SHA256,
        num_fcs=5, mcs_counts=list(STYLES), ev_counts=EV_COUNTS,
        seeds=SEEDS, scenarios_per_cell=100, aggregation='equal mean of100 per-scene metrics',
        image_formats=['png', 'svg'], styles=STYLES, metrics=outputs,
        plotting_source_sha256=sha(Path(__file__)), input_sha256=fingerprints,
        test_results_unchanged=True, no_new_evaluation=True))


if __name__ == '__main__':
    main()
