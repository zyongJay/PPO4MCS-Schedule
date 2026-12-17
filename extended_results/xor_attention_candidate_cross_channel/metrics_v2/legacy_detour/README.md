# OURS extended experiments: legacy EV detour figures

Four views correspond exactly to the existing `metrics_v2` groups:
`scale`, `electricity`, `waiting` (including30min), `energy_threshold`.
All cells use XORSGAT Best880 and the original100 fixed seeds4100–4199.

Each subdirectory contains one PNG/SVG pair, `summary.csv`, `scenarios.csv`,
and a hash/provenance manifest. The metric is the equal scene mean of
`legacy_ev_detour_total_km / detour_ev_count`, excluding only zero-match scenes
(valid counts are recorded). These are original saved matching detours,
without clipping negative values or taking absolute values. They retain the
known initialization/track-index bias; they are not the corrected geometry.

Original actual-position metric figures, scene/summary records and simulation
or GPU evaluation code are unchanged. No new simulations are performed.
All four views use line charts on a white background, preserving their original
series grouping and numerical data.

Additional `electricity/` and `scale/`3D rainbow surfaces have `_3d_legacy`
filenames. Their two horizontal axes are the original experiment variables;
surface heights are exactly the legacy line-plot means, without extrapolation.
Each includes `surface_points_legacy.csv` and `surface_3d_manifest.json`.
