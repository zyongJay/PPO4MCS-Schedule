# Legacy EV detour comparison — reporting only

Uses saved `legacy_ev_detour_total_km / detour_ev_count` per scene, then averages
the100 scene metrics equally. Zero-match scenes, if any, are excluded and valid
counts are recorded. No clipping or absolute-value conversion of negative legacy
distances. These values retain the known initialization/track-index bias.

`figures/ev_detour_distance_ev700_legacy.png` (andSVG): complete EV700 eight-policy
comparison, generated immediately from the existing800 scenes.

`figures/ev_detour_distance_vs_evs_legacy.png` (andSVG): EV300/400/500/600/700
eight-policy line chart, generated only when the full expansion is complete.

`tables/` stores scene-level old/new metric pairs and summaries; manifests store
source hashes and definitions. `_run/` holds deferred-render launch/progress.

Existing actual-position detour figures, raw data, GPU evaluator code and
simulation processes are not modified. No new simulations are needed.
