# EV300–700 / MCS40 / FCS5 comparison

New tests: EV=300,400,500,600; each of the same eight policies runs100 fixed
scenes (seeds4100–4199),200 steps. This adds3200 scenes. The original800 scenes
at EV700 are referenced read-only, without copying or overwriting their data.

Learned policies run on CUDA GPU0; Static and Greedy-gap and the simulator
remain CPU-based. There is no CPU fallback for learned policies. The reused
EV700 observations were evaluated on CPU; every table and result manifest
identifies their device and reference status, so the existingCPU point is not
misrepresented as a newGPU test. Tiny CPU/CUDA floating-point differences can
affect near-tied argmaxes; frozen weights, feature normalization, physical
rules, scene identities and metric definitions are unchanged.

Policies: XORSGAT Best880, gat-mappo, handcrafted(4prior), Static, MFCSCN,
sa-madrl-m, gat-d3qn-original, Greedy-gap. No training or auxiliary losses.
Energy mean40kWh/std16kWh; low threshold10kWh; max matching wait20min
(timeout detected25min). All checkpoints use the existing frozen registry.

Layout:

- `models/<policy>/ev<N>/`: new per-scene results and summaries.
- `tables/`: all4000 scene records and comparisons, including the EV700 reference.
- `figures/`: eight EV-count comparison line charts (PNG/SVG).
- `_run/`: preflights, provenance/source snapshots, plan, logs, launch/progress.
- `code/`: isolated wrappers around the existing verified collector/loaders.

MCS movement cost totals remain in data, charts use total/40. MCS and FCS
EV-profit parts remain separate; charts use their combined net profit.
Scene/cell failures are isolated and retried; incomplete work is never marked
complete. Learned models and buffers are checked for CUDA placement. GPU
preflights cover all32 cells (8steps each; full200 steps atEV600); their
recorded memory peaks determine the allowed formal concurrency (up to4).
