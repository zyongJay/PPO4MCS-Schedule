# Candidate supply-demand readout v1

First experiment only: XOR-Attention, native optimized MCS18/FCS10/EV13
features (all four count fields enabled), local_outcome_v1, PPO-only,1500
episodes/seed42. No old experiment sources/results are modified.

The original two XOR attention layers and separate Critic are unchanged,
including initial weights. A new Actor keeps B/U separate while constructing
candidate-conditioned demand and substitute-provider summaries, then scores
all actions (including Stay) through one266→64→32→1 SiLU MLP. Per-channel
queries72→32→16; first-layer context values32, second-layer own/candidate32.
Stay has two learned32d tokens and anchors its region at current MCS position.

Demand = own active EV neighbors intersect candidate EV neighborhood (candidate
self included), or all own EV neighbors for Stay. Supply = other providers
sharing at least one demand EV. Busy/recharging providers and full FCS remain;
their existing availability, energy and slot release features are preserved.
Every FCS is a single node, not duplicated per slot. Shared-demand attention
mass is evidence of structural relevance, NOT a service probability or a
claim that resources are actually feasible. Separate set-size features retain
cardinality. No explicit attraction/repulsion or fabricated success labels.

Geometry and masks use existing packed topology/current normalized positions.
Continuous distance biases use haversine/COMM_RANGE. No new simulator steps,
future trajectory reads, hypothetical assignments or Hungarian calls. Graph
features/edges are decoded once per Actor forward; all candidates are batched.
Only small provider×EV and boolean EV×EV maps are created, never path triples.
Context pooling uses first-layer B/U to avoid a silent fourth-hop expansion.

The Actor uses all five current observable context fields. Unlike historical
remaining-time-only inference, this version's reward-free inference computes
the same success/failure/net-profit/outstanding-request context as training.
Calling remaining-time-only choose() deliberately raises rather than silently
zeroing four fields. Full200-step parity is covered by tests.

Loss: Actor = PPO_clip_loss −0.01 entropy; Critic =0.5 MSE. No auxiliary head,
labels, geometry calibration, candidate rank loss or changed reward weights.
Existing shared-graph compact buffer, append logs, five PPO epochs, microbatch128,
eight episodes/update, per10-update CUDA cleanup and six plots are reused.

Code: `experiments/candidate_supply_demand_v1/`

Results: `experiments/candidate_supply_demand_v1/results/xor_attention/`

Run from repository root:

```bash
.venv/bin/python -m unittest experiments.candidate_supply_demand_v1.test_readout -v
.venv/bin/python -u experiments/candidate_supply_demand_v1/train.py --device cuda --episodes 1500
.venv/bin/python experiments/candidate_supply_demand_v1/launch.py
```

Default validation80 episodes,
16 seeds4000..4015, checkpoint every40. Latest is the primary endpoint; Best
retains the existing success-within0.1pp then net-profit selection rule.
Test4100..4199 and provisional6000..6199 are excluded from training/validation;
the latter still require historical seed-manifest audit before claiming a
new independent test. No fixed-scene evaluation is auto-started by this entry.

This first run evaluates the bundled readout change, not XOR superiority alone.
Matched product/unsigned readout controls are planned but NOT launched here.

`launch.py` is the formal detached entry: one new user systemd service, stdout
`results/xor_attention.stdout.log`, launch identity`results/xor_attention.launch.json`.
It refuses existing outputs and never stops or changes any other process.
Use either the foreground train command OR detached launcher, not both.

## Resume after the float32 replay guard stop

The first run saved episode1176, then stopped before the next PPO update:
batch-shaped GPU roundoff crossed strict2e-5. Reproduction confirmed no Dropout
and original-rollout-group replay below2e-5. The isolated `ppo.py` preserves all
original PPO math/metrics and the normal strict2e-5 gate. For raw error up to1e-4
ONLY, it additionally replays affected ORIGINAL graph groups, requires their
saved action logs to pass2e-5, and requires full normalized action probabilities
to agree within1e-5 absolute and1e-8 KL. Otherwise it still stops. Recheck results
are appended to`numerical_replay_checks.jsonl`; raw error remains in the CSV.

```bash
.venv/bin/python experiments/candidate_supply_demand_v1/resume.py
```

This creates a detached resume service targeting the SAME1500 total episodes.
It archives the old checkpoint/config and a separate resumed source snapshot
inside`results/xor_attention/resume_history/`, leaving the original source snapshot
intact. The migrated checkpoint only advances source metadata: model weights,
Adam state, RNG, episode/selection and training config are preserved. Only the
known local trainer/numeric-check additions are permitted; unrelated changes
are rejected. Output curves/CSVs continue in the original result directory.
