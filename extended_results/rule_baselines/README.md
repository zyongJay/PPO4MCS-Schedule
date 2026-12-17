# Reusable rule-baseline cross-size evaluation

Shared interface for Static and Random; outputs are ../Static/ and ../Random/.
These are rules, not learned networks: no training/checkpoint/neural observation/
graph encoding/reward computation. Physical neighbor lists are still necessary.
Original policies, RuleEngine, High, matching and metrics are imported without
editing their source. Static always Stay during Serve but allows actual service
and recharge movement. Random uniformly selects safe legal IDs including Stay,
with uniform seeded by [scenario_seed,step,mcs_id,0], never padded actions.

FCS5; MCS10/20/30/40/50; EV100/200/300/400/500. All50 policy/scale cells rerun100
scenarios4100–4199 for200steps. No historical results are silently substituted.
The reference10-plus-extra-MCS generator is identical in semantics to the RL
cross-size tests; **every scene's full initial physical hash must match the RL
result for that exact size/seed**. Existing RL results stay read-only.

Preflight: historical full200-step parity for Static/Random at M10/EV300, then
eight-step runs at each other scale; all50 must pass before formal tests.
Calls to model observations/global-state building are explicitly forbidden in
each running World. Each formal cell saves100 individual rows, mean and
population standard deviation, protocol/source/data hashes and completion flag.

All six primary business metrics plus provider success counts, margins,
nonservice mobility cost, failures and unresolved counts are retained. Success
means matched/(matched+failed), not completed charging. Each scene is computed
first, then100 scenes are equally averaged. Net profit excludes FCS-to-MCS
recharge income; total actual MCS movement cost is diagnostic, not deducted a
second time. Other definitions exactly match the completed RL evaluations.

After all cells finish, plot six metrics for each policy as PNG/SVG only, with
the user-specified colors/line styles/hollow markers for M10–50. Four single-
thread CPU workers run in a low-priority independent user service; no training
GPU or unrelated process is touched, and no recurring monitor is installed.

From repository root:

```sh
.venv/bin/python -B extended_results/rule_baselines/launch.py
.venv/bin/python -B extended_results/rule_baselines/evaluate_scale.py --policy static --mcs 10 --evs 300 --check
.venv/bin/python -B extended_results/rule_baselines/plot_results.py --policy static
.venv/bin/python -B extended_results/rule_baselines/plot_results.py --policy random
```

Launch metadata, source snapshot, suite log and suite completion are here;
per-policy completion, results, manifests, figures and REPORT.md are inside
../Static/ and ../Random/. Duplicate launches/results are refused.
