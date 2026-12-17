# Best/Latest fixed100

Sequential200 full scenes: Best800 and Latest1500, each seeds4100..4199,
200steps, CPU/one Torch thread, masked argmax. All4count features stay enabled;
new Actor receives the same5current context fields as in training.

Before each model, native Agent greedy versus reward-free inference is checked
for200steps on4100: observations, context, actions, physics and count fields.
Formal tests are Actor-only, without reward ledgers, auxiliary losses or Critic.
Physical initial scene hashes must match both static/random baselines and the
old withprior XOR tests. Dataset/checkpoint/training/inference source hashes are
verified before/after; Best's pre-resume training source is resolved through
the audited1176migration, with unchanged Actor/inference source files.

Uses the existing baseline metrics: success/(success+failure) per scene then
equal scene means; provider booking margin minus MCS nonservice movement cost;
EV matched-or-failed wait; per-MCS and per-FCS idle counters; diagnostic all-MCS
movement cost (not subtracted twice); MCS/FCS success counts.

`python -m experiments.candidate_supply_demand_v1.evaluation.evaluate --check-only`
validates both checkpoints without writing results. `--parity-only` runs the
two200step native parity checks. Default executes both100scene tests and writes
scenario CSVs, summaries, manifests, comparison to the frozen old XOR results,
paired scene-bootstrap intervals and a REPORT.md. Historical model rows are
reused, never retrained or rewritten. No independent training-seed CI is claimed.

`python -m experiments.candidate_supply_demand_v1.evaluation.launch` launches ONE
detached user systemd CPU process, without automatic follow-ups or monitors.
The two checkpoint tests run sequentially in that process, not concurrent
worlds sharing RNG. No other process is stopped or modified.

Results:
`results/xor_attention/evaluations/best_latest_seeds4100_4199_20261029/{best,latest}/`
and the combined summary/REPORT at their parent. This code is in a subdirectory
so adding evaluation does not alter the frozen top-level training-source glob.
