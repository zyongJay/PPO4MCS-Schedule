# Seven-model fixed-scene comparison

This directory compares the seven user-selected methods, replacing the previous
Static/Random/XOR three-policy figures and comparison_data.csv.

Models: XORSGAT Best880 (OURS), gat-mappo, handcrafted(4prior), Static,
MFCSCN, sa-madrl-m, gat-d3qn-original. Names and checkpoint identities follow
../compared_models_checkpoints/manifest.json; handcrafted(4prior) is the user's
registered name for the NodeOnly checkpoint. Static is a rule policy with no
checkpoint. It replaces Greedy-gap only in these comparisons; original
Greedy-gap test data remains unchanged.

EV counts:100/200/300/400/500/600/700, MCS=10, FCS=5. Each configuration uses
100 paired seeds4100–4199 and200steps, for49 cells/4900 saved scenes.

Eight line charts (PNG and SVG):

1. success_rate_vs_evs: matched/(matched+failed), unresolved excluded.
2. fcs_mcs_net_profit_vs_evs: total EV-only operating net profit; MCS/FCS parts saved.
3. ev_waiting_time_vs_evs: IEV request to matching/failure; resolved EVs only.
4. ev_detour_distance_vs_evs: actual-position planned extra route, per matched EV.
5. mcs_idle_time_vs_evs: mean idle minutes per MCS.
6. fcs_idle_time_vs_evs: mean fully-empty-station minutes per FCS.
7. mcs_cost_vs_evs: average movement cost per MCS, CNY/MCS, NOT fleet total.
8. avg_mcs_charging_revenue_vs_evs: EV charging sales revenue per MCS.

Only the eight canonical filenames above are kept, each as PNG and SVG. These
are two useful formats of the same figure, not separate experiments. Redundant
models_* image copies, duplicate cost tables and the alias manifest were moved
to a recoverable archive; cleanup_manifest.json records the exact locations.
All plots use white backgrounds and the same seven legend entries. Random and
Greedy-gap are not members of this comparison.

Static's six historical metrics are used immediately. Until the supplementary
test finishes, its detour and average charging-sales metrics are blank in tables
and omitted from those two charts (explicit pending annotation, never zero).
Completed supplementary cells in ../Static/metrics_v2/cells/ are preferred
automatically. Supplement status: ../Static/metrics_v2/progress.json.

comparison_data.csv contains49 compact summary rows. models_combined_summary.*
contains full metrics and uncertainty/count fields; models_all_scenarios.csv
contains4900 scene rows. Original mcs_cost is preserved as fleet total, with
avg_mcs_movement_cost = mcs_cost / num_mcs added separately. Original per-model
cell files are never changed. Separate FCS/MCS EV profit parts remain available.

Replot from saved results only (no simulator/training):

    .venv/bin/python -B extended_results/comparison_among_models/plot_results.py

plots_manifest.json is the single figure/data manifest. The models_ prefix is
retained only on the distinct full-summary and raw-scene tables, not images.
To regenerate all
extended MCS-cost plots and their dedicated cost tables, subsequently run:

    .venv/bin/python -B extended_results/average_mcs_cost.py

These results retain the original simulation, including its known reset/track
inconsistency. Actual-position detour reporting is corrected, but this is not
an evaluation of a repaired physical environment.
