"""Plot complete cross-size results with the user-specified MCS styles."""
import argparse
import json
import os
import sys

sys.dont_write_bytecode = True
from protocol import (HERE, EV_COUNTS, EPISODE, CHECKPOINT_SHA256, SEEDS, now, sha,
                      directory, write_csv, write_json)

STYLES = {
    10: dict(color='black', linestyle='-', marker='s'),
    20: dict(color='red', linestyle='--', marker='o'),
    30: dict(color='blue', linestyle='--', marker='^'),
    40: dict(color='#e377c2', linestyle='--', marker='v'),
    50: dict(color='green', linestyle='--', marker='D'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mcs-counts', type=int, nargs='+', choices=STYLES, default=[10])
    args = parser.parse_args()
    if len(args.mcs_counts) != len(set(args.mcs_counts)):
        parser.error('MCS counts must be unique')
    os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MultipleLocator
    summaries = []
    with plt.rc_context({'font.family':'DejaVu Sans', 'font.size':11,
                         'axes.spines.top':False, 'axes.spines.right':False}):
        fig, ax = plt.subplots(figsize=(7.4, 4.8), layout='constrained')
        for mcss in args.mcs_counts:
            points = []
            for evs in EV_COUNTS:
                folder = directory(evs, mcss)
                if not (folder / 'completed.json').is_file():
                    raise ValueError('Incomplete test: ' + str(folder))
                data = json.loads((folder / 'summary.json').read_text())
                if (data['scenarios'], data['num_fcs'], data['num_mcs'], data['num_ev']) != (100,5,mcss,evs):
                    raise ValueError('Wrong size/scenario count')
                manifest = json.loads((folder / 'manifest.json').read_text())
                if ((data['checkpoint_kind'], data['checkpoint_episode']) != ('best', EPISODE)
                        or manifest['checkpoint_sha256'] != CHECKPOINT_SHA256):
                    raise ValueError('Mixed checkpoints')
                points.append(data['charge_success_rate'])
                summaries.append(data)
            style = STYLES[mcss]
            ax.plot(EV_COUNTS, points, **style, linewidth=1.5, markersize=6.5,
                    markerfacecolor='white', markeredgecolor=style['color'],
                    markeredgewidth=1.3, label=f'M={mcss}', clip_on=False)
        ax.set_xlabel('Number of EVs')
        ax.set_ylabel('Proportion of successfully charged EVs')
        ax.set_xticks(EV_COUNTS)
        ax.set_xlim(min(EV_COUNTS), max(EV_COUNTS))
        ax.set_ylim(top=1.00)
        ax.yaxis.set_major_locator(MultipleLocator(.05))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.grid(True, axis='both', linestyle='--', alpha=.3, linewidth=.6)
        ax.legend(frameon=False, handlelength=2.8, loc='best')
        for extension in ('png','svg'):
            fig.savefig(HERE / f'success_rate_vs_evs.{extension}', dpi=300)
        plt.close(fig)
    (HERE / 'success_rate_vs_evs.pdf').unlink(missing_ok=True)
    write_csv(HERE / 'combined_summary.csv', summaries)
    write_json(HERE / 'combined_summary.json', summaries)
    report = [f'# Cross-size inference: Best{EPISODE}', '',
              'Same checkpoint, CPU argmax, seeds4100–4199,200steps/scene. No training or fine-tuning.',
              'FCS=5; all four node count features enabled; training normalization references frozen.',
              'Success means service matching, not completed physical charging. Scene success/(success+failure) is averaged equally over100 scenes.',
              'All35 cells are freshly evaluated with Best880; reference FCS/EV inputs are preserved and extra MCS are deterministically positioned.', '',
              '|FCS|MCS|EV|Success/%|Net profit|EV delay/min|MCS successes|FCS successes|',
              '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        report.append(f'|{s["num_fcs"]}|{s["num_mcs"]}|{s["num_ev"]}|{100*s["charge_success_rate"]:.4f}|'
                      f'{s["total_ev_charging_net_profit"]:.2f}|{s["avg_ev_charging_delay_min"]:.4f}|'
                      f'{s["mcs_success_count"]:.2f}|{s["fcs_success_count"]:.2f}|')
    (HERE / 'REPORT.md').write_text('\n'.join(report)+'\n')
    write_json(HERE / 'success_rate_plots_manifest.json', dict(generated_at=now(),
        checkpoint_episode=EPISODE, checkpoint_sha256=CHECKPOINT_SHA256,
        seeds=SEEDS, ev_counts=EV_COUNTS, mcs_counts=args.mcs_counts,
        values_by_mcs={str(m): [s['charge_success_rate'] for s in summaries
                              if s['num_mcs'] == m] for m in args.mcs_counts},
        output_sha256={p.name: sha(p) for p in HERE.glob('success_rate_vs_evs.*')
                       if p.suffix in ('.png', '.svg')}))
    print('PLOT_COMPLETE ' + str(HERE / 'success_rate_vs_evs.png'),flush=True)


if __name__ == '__main__':
    main()
