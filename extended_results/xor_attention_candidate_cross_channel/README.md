# XOR-Attention cross-channel Best880: extended evaluations

The canonical directory now matches the active model identity:
**`xor_attention_candidate_cross_channel`, Best880**. The old
`xor_attention_candidate_supply_demand` path is a compatibility symlink for
immutable historical manifests and source snapshots. It contains no duplicate
results. Frozen provenance, scene data, weights and figure bytes are preserved.

Checkpoint: `experiments/candidate_cross_channel_v1/results/xor_attention/checkpoints/best_model.pt`.
SHA256: `ae1bd31787f4fd5aba4af9e2d9b135bb10c9f9c523f4f8bf17cc3682efd7d5a8`.
Historical native fixed100 result: **85.018734456%** (seeds4100–4199).
The native historical test under the training directory is preserved as the
parity reference. Every newly evaluated reference scene must reproduce all
16 business metrics and the initial-world hash exactly (numeric tolerance1e-8).

## Model and unchanged evaluation contract

Two-layer XOR-Attention,32 dimensions per B/U channel, candidate-conditioned
demand/substitute-supply readout, plus explicit MCS-B/EV-U and MCS-U/EV-B
cross-channel interactions. Actor65221 parameters. Training reward is
`local_outcome_v1`; PPO-only, no auxiliary loss; four raw neighborhood count
features enabled. All weights are frozen during evaluation.

Train scale: MCS10,FCS5,EV300. Across test sizes, raw count reference maxima
stay `[300,300,10,15]`, readout count references stay `[300,14]`, profit context
denominator8000. Context ratios use actual EV count. No clipping/rescaling of
trained reference counts, no Critic/reward/auxiliary computation, no training.
Simulator configuration changes are process-local; no shared source is patched.

## Complete replacement grid

-35 scale cells: FCS5; MCS10/20/30/40/50; EV100/200/300/400/500/600/700.
-25 waiting cells: EV300,FCS5; the same five MCS counts; timeout detection at
  10/15/20/25/30min, plotted as last allowable matching wait5/10/15/20/25min.
-100 scenes per cell, seeds4100–4199;200steps, CPU single-thread inference,
  deterministic argmax, two independent evaluation workers.
-All60 cells are freshly evaluated, including the reference scale and the
  repeated original-timeout waiting cells. No Best800 metrics are relabeled.

Scale cells: `result_5_<MCS>_<EV>/`. Waiting cells:
`waiting_limit_sensitivity/result_5_<MCS>_300_delay_<TIMEOUT>/`.
Each stores all16 per-scene business metrics, mean/population standard
deviation, model/checkpoint hashes, source hashes, graph audit, scene identities
and completion record. Static/Random initial physical states must match exactly.
Those policies and their archived results are retained unchanged.

Success is matched/(matched+failed), not completed physical charging; unresolved
EVs are excluded. Net profit=MCS EV margin+FCS EV-only margin−MCS nonservice
movement cost; exclude FCS-to-MCS recharge sales. `mcs_cost` is an additional
all-movement diagnostic and must not be deducted a second time. EV delay is
pre-matching wait, not travel/physical charging time. Means equally weight scenes.

`mcs_extension/paired_world.py` retains the previous paired physical generator:
original10 MCS/FCS/EV prefixes are unchanged; extra MCS use independent local
RNG streams and nested positions. Every requested node participates in the graph.

## Execution and progress

```sh
.venv/bin/python -B extended_results/xor_attention_candidate_cross_channel/launch_best880.py
```

The launcher starts only this replacement as a detached low-priority user
systemd service. It never controls unrelated processes. No recurring monitor.
Canonical entry points: `run_best880.py`, `evaluate_best880.py`.
Legacy command-line runners forward to these Best880 entry points; old
implementation bodies/source snapshots are historical code, not active results.

Progress: `launch_best880.json`, `suite_best880.log`, `progress.json`, `logs/`.
Full completion: root `completed.json`; failures: `failed.json`.
`replacement_manifest.json` records the removed Best800 artifact inventory and
protected hashes. Old expansion results/figures were removed without a backup;
both original training checkpoints and their native historical tests remain.

## Plots

All scale tables and six PNG/SVG figure pairs regenerate after35 scale cells.
The mixed Static/Random/XOR comparison regenerates from Best880 and unchanged
rule results. The waiting-limit plot regenerates after25 waiting cells, keeping
the requested label `Maximum charging delay(min)` and ticks5/10/15/20/25.

```sh
.venv/bin/python -B extended_results/xor_attention_candidate_cross_channel/plot_results.py --mcs-counts 10 20 30 40 50
.venv/bin/python -B extended_results/xor_attention_candidate_cross_channel/plot_business_metrics.py
.venv/bin/python -B extended_results/xor_attention_candidate_cross_channel/waiting_limit_sensitivity/plot_results.py --plot-only
```
