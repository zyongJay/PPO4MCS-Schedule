"""Local training-curve style; no dependencies on other experiment folders."""

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

METRICS = [
    ('actor_total_loss', 'Actor loss', '', 'training_unique_updates', 5, 1.),
    ('critic_loss', 'Local Critic loss (half MSE)', '', 'training_unique_updates', 5, 1.),
    ('local_return_per_mcs', 'Local Outcome return / MCS', '', 'training', 40, 1.),
    ('charge_success_rate', 'EV success / resolved', '', 'training', 40, 1.),
    ('avg_ev_charging_delay_min', 'EV wait delay (min)', '', 'training', 40, 1.),
    ('total_ev_charging_net_profit', 'MCS + FCS operating net profit', '', 'training', 40, 1.),
]

def draw_group(container, group, data):
    axes = container.subplots(2, 3, squeeze=False)
    for i, (run, label) in enumerate(zip(group['runs'], group['labels'])):
        color = COLORS[i]
        for ax, (metric, title, ylabel, source, window, scale) in zip(axes.flat, METRICS):
            x, raw, smooth = data[run][metric]
            ax.plot(x, smooth, color=color, lw=1.5, label=label, zorder=3)
    for ax, (metric, title, ylabel, source, window, scale) in zip(axes.flat, METRICS):
        ax.set(title=title, xlabel='Episode')
        ax.grid(alpha=.2)
        legend = ax.legend(loc='best', fontsize=9, framealpha=.9)
        assert [item.get_text() for item in legend.get_texts()] == group['labels']
    return axes
