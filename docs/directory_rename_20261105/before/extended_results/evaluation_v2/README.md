# Full business-metric extension v2

This independent suite fills the missing EV detour KPI by replaying completed
tests, adds the EV-energy-mean/low-threshold grid, and tests the seven explicitly
selected comparison policies. It does not change trained weights, shared source
files, rewards, or existing results. Native300-scene preflights reproduce all16
previous business metrics. Matching/physics and all learned reference scales
stay unchanged apart from the requested process-local environmental variables.

## Four OURS grids, same Best880

1. EV100/200/300/400/500/600/700 × MCS10/20/30/40/50; FCS5.
2. Energy mean30/35/40/45/50 × std8/10/12/14/16; EV300,MCS10,FCS5.
3. MCS10/20/30/40/50 × maximum allowable matching wait5/10/15/20/25min;
   EV300,FCS5. Timeout detection is one5min step later; charging cap stays40kWh.
4. Energy mean30/35/40/45/50 × low-power threshold5/10/15kWh;
   std16,EV300,MCS10,FCS5,maximum matching wait20min.

Existing grids are replayed because their saved rows cannot reconstruct EV
detours. All existing16 KPI values are checked against corresponding historical
rows. Identical cells across grids/comparison are evaluated only once.
OURS89 unique cells + six other policies × seven EV counts =131 cells,
13100 scenarios.100 seeds4100–4199 per cell,200steps, greedy CPU inference.

## Comparison

XORSGAT Best880, GAT-MAPPO latest1500, user-named handcrafted(4prior) (actual
NodeOnly latest1500), Greedy-gap, MFCSCN Best1360 plus frozen forecaster,
SA-MADRL-M-optimized latest1500, original GAT-D3QN latest1500. Use the exact
copies registered in `../compared_models_checkpoints/manifest.json`.
EV100–700, fixed MCS10/FCS5. Dynamic layouts include all requested EVs;
learned tensors/parameter count remain unchanged. Training reference raw counts
remain300/300/10/15, readout counts300/14, original GAT-D3QN degrees divide314.
MFCSCN retains its frozen predictor, with no new fitting.

## KPI definitions and saved fields

- Success = matched/(matched+failed); unresolved EVs excluded.
- System EV-service net profit = MCS EV-service operating net profit + FCS
  EV-only margin. Both components are saved separately. FCS-to-MCS sales excluded;
  service energy costs already in order margins, nonservice MCS travel deducted.
- EV average matching wait = wait counter×5min over matched+failed EVs.
- EV average detour = sum actual-position service detours / matched EV count,
  including reset matches. At matching, capture the actual EV position, charger,
  and next waypoint; use d(EV,charger)+d(charger,next)-d(EV,next).
  The legacy EV.detour_dist_km field sometimes subtracts a different track point
  and can be negative. Its values and negative counts are saved separately;
  original matching, booked energy, income, and simulator code are unchanged.
  This is incremental service-route distance,
  not all EV travel and not physical charging-completion distance. Save total,
  denominator, per-initial-EV mean, and MCS/FCS split totals/counts as well.
- MCS/FCS idle times keep the existing counters; MCS includes quasi repositioning.
- MCS movement cost = all actual fleet travel energy×RC_PRICE, excluding
  supplied charging energy and battery purchases. Do not deduct it twice.
- Average MCS EV charging sales revenue = EV payments to MCS / MCS count;
  not margin/net profit. Save for every cell. Plot it for the electricity grid
  and, following the user's final explicit request for eight comparison figures,
  for the EV-count/model comparison. Other OURS grids plot the first seven KPIs.

Undefined metrics are null/blank, not fabricated zeros; valid-scenario counts
and population standard deviations are saved. Normal energy samples remain
unclipped to preserve native behavior. Original40/16 construction/track selection
is preserved; only reset-time episode energy changes, using paired random draws.
The low-power threshold changes consistently in all loaded simulator/observation
aliases for that worker, including native EV state transitions; no file patch.

## Locations and execution

Per-model rows/summaries/manifests: `<model>/metrics_v2/cells/<case>/`.
OURS keeps its existing directory `xor_attention_candidate_supply_demand`;
new views/figures are in its `metrics_v2/{scale,electricity,waiting,energy_threshold}`.
Eight seven-policy comparison figure pairs and raw/summary tables are written
to `../comparison_among_models/` with `models_` prefix. Old figures are retained
as historical outputs and are not mistaken for these new seven-policy plots.
All plots use white backgrounds; electric-distribution plots retain grouped
hatched bars and the requested `Average residual electricity of EVs(kwh)` label.

Detached service: `launch.py`; execution plan: `plan.json`; progress:
`progress.json`, `suite.log`, `logs/`; full completion: `completed.json`;
errors: `issues.json`, per-cell `scene_errors.json`, and final `incomplete.json`
if any required inputs remain missing. Four single-thread workers, no GPU or unrelated-process
control, no automatic monitoring or follow-up. Comparison plots are produced
first, then remaining OURS grids. Check source/weight hashes and all17 preflights
before formal execution. Model checkpoints and all historical artifacts remain.

## Recovery and fault isolation

Restart a failed/inactive batch with `launch.py --resume`; an active batch is
never duplicated or stopped. Successful scene rows are flushed immediately and
resumed by seed. A failed scene is recorded and other scenes continue, followed
by a retry; a failed cell or plot does not cancel other cells or views. Failed
cells are retried after independent work. Partial cells are never marked complete
or included as complete plot inputs. A global source/checkpoint integrity failure
is recorded explicitly, because proceeding with changed inputs would be unsafe.

Old metric-version partial rows cannot reconstruct actual-position detours.
They are moved to per-cell `prior_metric_attempts/` and replayed, with their
original16 metrics checked for parity. Old launch/failure metadata is kept in
`history/`, logs are appended, and code snapshots use immutable
`source_revisions/<hash>/` directories. The original snapshot is not overwritten.
