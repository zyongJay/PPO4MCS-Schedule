"""Save all metrics in tables; draw only the success-rate comparison."""
import argparse
import json
import math
import os
import sys

sys.dont_write_bytecode = True
from settings import (CODE, ROOT, MODEL, CHECKPOINT, SEEDS, HORIZON, MCS_COUNTS,
                      DELAYS, EVS, now, sha, read_csv, write_csv, write_json,
                      summarize, result_directory)
from protocol import EPISODE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot-only', action='store_true',
                        help='Redraw figures without rewriting aggregate data tables.')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / 'demo'))
    sys.path.insert(0, str(ROOT))
    from experiments.baselines.nodeonly.self_feature.evaluation.metrics import METRICS
    from protocol import verify_sources
    verify_sources()
    summaries, all_rows, sources, paired = [], [], {}, {}
    matching_waits = {}
    for m in MCS_COUNTS:
        for d in DELAYS:
            folder = result_directory(m,d)
            if not (folder / 'completed.json').is_file():
                raise ValueError('Incomplete test: ' + str(folder))
            rows = read_csv(folder / 'scenarios.csv')
            if [int(r['scenario_seed']) for r in rows] != SEEDS:
                raise ValueError('Unexpected scenario seeds')
            manifest = json.loads((folder / 'manifest.json').read_text())
            if manifest['checkpoint_sha256'] != sha(CHECKPOINT):
                raise ValueError('Mixed checkpoints')
            timeout = manifest['timeout']
            step_min = timeout['step_duration_min']
            # Timeout is detected before matching, one step after the last
            # permitted matching opportunity. Keep recorded timeout data intact.
            matching_wait = d - step_min
            if (step_min != 5 or timeout['maximum_charging_delay_min'] != d
                    or timeout['runtime_timeout_threshold'] * step_min != matching_wait):
                raise ValueError('Unexpected timeout-to-matching-wait mapping')
            if d in matching_waits and matching_waits[d] != matching_wait:
                raise ValueError('Inconsistent matching wait across MCS counts')
            matching_waits[d] = matching_wait
            identities = json.loads((folder / 'scene_identities.json').read_text())
            if [r['scenario_seed'] for r in identities] != SEEDS:
                raise ValueError('Unexpected identity seeds')
            if m in paired and identities != paired[m]:
                raise ValueError('Deadlines did not share the same exogenous scenarios')
            paired[m] = identities
            for row in rows:
                if (int(row['steps']), int(row['num_mcs']), int(row['num_ev']),
                    int(row['num_fcs']), int(row['maximum_charging_delay_min'])) != (HORIZON,m,EVS,5,d):
                    raise ValueError('Mixed experimental settings')
            expected = summarize(rows, METRICS)
            summary = json.loads((folder / 'summary.json').read_text())
            if summary['maximum_charging_delay_min'] != d:
                raise ValueError('Wrong deadline in summary')
            for key,value in expected.items():
                if isinstance(value, (float,int)):
                    if not math.isclose(value, summary[key], abs_tol=1e-10, rel_tol=0):
                        raise ValueError('Summary mismatch: ' + key)
                elif summary[key] != value:
                    raise ValueError('Summary identity mismatch')
            summaries.append(summary)
            all_rows.extend(rows)
            for name in ('scenarios.csv','summary.json','manifest.json','completed.json','scene_identities.json'):
                path = folder / name
                sources[str(path.relative_to(CODE))] = sha(path)
    if not args.plot_only:
        write_csv(CODE / 'combined_summary.csv', summaries)
        write_json(CODE / 'combined_summary.json', summaries)
        write_csv(CODE / 'all_scenarios.csv', all_rows)
    x_values = [matching_waits[d] for d in DELAYS]
    os.environ.setdefault('MPLCONFIGDIR', str(CODE / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MultipleLocator
    sys.path.insert(0, str(MODEL))
    from plot_results import STYLES
    with plt.rc_context({'font.family':'DejaVu Sans', 'font.size':11,
                         'axes.spines.top':False, 'axes.spines.right':False}):
        fig, ax = plt.subplots(figsize=(7.4,4.8), layout='constrained')
        for m in MCS_COUNTS:
            values = [s['charge_success_rate'] for s in summaries if s['num_mcs']==m]
            style = STYLES[m]
            ax.plot(x_values, values, **style, linewidth=1.5, markersize=6.5,
                    markerfacecolor='white', markeredgecolor=style['color'],
                    markeredgewidth=1.3, label=f'M={m}', clip_on=False)
        ax.set_xlabel('Maximum charging delay(min)')
        ax.set_ylabel('Proportion of successfully charged EVs')
        ax.set_title('XOR: EV = 300, FCS = 5')
        ax.set_xticks(x_values)
        ax.set_xlim(min(x_values),max(x_values))
        ax.set_ylim(top=1.00)
        ax.yaxis.set_major_locator(MultipleLocator(.05))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.grid(True, axis='both', linestyle='--', alpha=.3, linewidth=.6)
        ax.legend(frameon=False, handlelength=2.8, markerfirst=True)
        for extension in ('png','svg'):
            fig.savefig(CODE / f'success_rate_vs_maximum_charging_delay.{extension}', dpi=300)
        plt.close(fig)
    write_json(CODE / 'plots_manifest.json', dict(generated_at=now(),
        checkpoint_sha256=sha(CHECKPOINT), checkpoint_episode=EPISODE,
        input_sha256=sources, cells=25, scenarios=2500, all_metrics_saved=list(METRICS),
        plot_only='charge_success_rate', x_label='Maximum charging delay(min)',
        x_semantics='maximum allowable matching wait; timeout detected one step later',
        recorded_timeout_minutes=list(DELAYS), plotted_matching_wait_minutes=x_values,
        timeout_to_matching_wait_offset_min=-5, original_matching_wait_min=20,
        legend='MCS count', styles=STYLES, original_actual_deadline_min=25,
        exogenous_scenarios_paired=True,
        output_sha256={p.name:sha(p) for p in CODE.glob('success_rate_vs_maximum_charging_delay.*')}))
    print('PLOT_COMPLETE ' + str(CODE / 'success_rate_vs_maximum_charging_delay.png'), flush=True)


if __name__ == '__main__':
    main()
