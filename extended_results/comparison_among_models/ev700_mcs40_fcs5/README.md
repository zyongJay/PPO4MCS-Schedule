# EV=700 / MCS=40 / FCS=5 — independent model comparison

This test does not replace the original parent-directory comparison, which
holds MCS=10 and FCS=5 while varying EV count from100 to700.

Policies: XORSGAT (Best880), gat-mappo, handcrafted(4prior), Static, MFCSCN,
sa-madrl-m, gat-d3qn-original. Frozen checkpoints come from the existing
`extended_results/compared_models_checkpoints/manifest.json`; no retraining.

Each policy uses the same100 seeds4100–4199 and200 simulator steps.
Energy distribution remains mean40kWh/std16kWh, low threshold10kWh.
Maximum matching wait remains20min (timeout detection at25min).
Simulator/matching/pricing physics and trained feature normalizers stay frozen.
Detour reporting uses the same actual-position geometry as current comparisons.

Directory layout:

- `models/<policy>/`: per-scene CSV, full summary, provenance, completion/error state.
- `tables/`: seven-model comparison, full summaries, all700 scene records.
- `figures/`: one PNG/SVG pair for each of the eight metrics, model-wise bars.
- `_run/`: launch/plan/progress, logs, full-scene preflights, source snapshot.
- `code/`: isolated entry points; shared evaluation/trained source is not edited.
- `results_manifest.json`: final input/output hashes and metric definitions.

Fleet-total MCS movement cost is retained in raw records; charts show the cost
per MCS (total/40). MCS and FCS EV charging profit components remain separate;
the profit chart uses their combined net profit. Undefined metrics remain null.

Failures are isolated per scene and per policy, with retries. Completion is
declared only after all700 scenes, paired-world checks and final outputs pass.
