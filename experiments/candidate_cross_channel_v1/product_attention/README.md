# Product routing / identical cross-channel interactions

Matched control for the completed `candidate_cross_channel_v1` XOR model.
The ONLY functional change is Actor AND Critic layer2 routing:

- Product B ← positive B, negative U, self B.
- Product U ← positive U, negative B, self U.
- First layer remains B←positive initial / U←negative initial, both with self.

The cross-channel Actor itself is inherited unchanged: MCS_B/EV_U and
MCS_U/EV_B pairs, four32→32 projections, product/absolute difference,128→32
compression per pair,330→64→32→1 scorer, original Stay tokens and masks.
Branch names are not supervised physical variables. No rewiring/renaming,
hardcoded score signs, auxiliary labels, loss terms or reward changes.

All Actor65221 and Critic82721 initial parameter tensors, order, RNG state and
optimizer references match the seed-matched XOR control. Route replacement
rebinds the original modules without initializing anything or copying weights
from a trained checkpoint. Fresh seed42,1500episodes,200steps, native4statistics,
full5context, local_outcome_v1, PPO-only, same validation/seeds/selection,
accelerated shared-graph buffer, append logging, per10-update cache cleanup,
six plots and strict/numeric-only replay safeguards are retained.

Code is nested so no historical training source glob is changed.
The reused product route kernel is explicitly included in the new source hash.
Model/version/checkpoints are isolated; XOR checkpoints are rejected.

Outputs: `experiments/candidate_cross_channel_v1/results/product_attention/`.
Default tests use temporary CPU runs; no test weights are reused for training.

```bash
.venv/bin/python -m unittest experiments.candidate_cross_channel_v1.product_attention.test_product -v
.venv/bin/python -m experiments.candidate_cross_channel_v1.product_attention.launch --episodes 1500
```

The launcher creates only this experiment's detached GPU user service; closing
Codex does not stop training. It refuses previous run/log/launch artifacts and
does not signal/stop/modify any other process or create automatic followups.
