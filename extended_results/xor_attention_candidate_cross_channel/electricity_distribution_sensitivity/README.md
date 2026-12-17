# Best880: EV initial remaining-energy distribution sensitivity

Fixed EV300, MCS10, FCS5; XOR-Attention cross-channel Best880, frozen policy.
25 cells: normal mean30/35/40/45/50kWh × standard deviation8/10/12/14/16kWh.
Each cell uses100 seeds4100–4199,200steps, CPU single-thread argmax. Two workers,
detached low-priority job; no training, Critic, auxiliary loss or learning reward.
Native wait rule remains maximum matching wait20min, timeout detection25min.

## Controlled intervention

The original constructor rejects some tracks based on an energy sample. Merely
changing its mean/std would change the EV population/trajectories and confound
the comparison. We keep original construction at40/16, and change **only the
episode reset energy distribution**, which is the starting energy actually
used by native training/evaluation. `need_power`, EV state, reset matching and
subsequent physics are then computed by their original methods.

Provider placements, EV positions, selected tracks and trajectory lengths are
identical across cells for each seed. Standard-normal draws are paired:
`energy(mean,std) = mean + std*z`, with the same z for every cell of a seed.
The40/16 cell must reproduce all16 native Best880 business metrics for all100
scenes. Original Best880 normalization and weights are unchanged.

Normal samples are **not clipped**, matching the native simulator. Negative
and over60kWh counts, realized initial mean/std/min/max are recorded. X values
are configured normal means, not the empirical means of300 finite samples.
No running size/waiting-suite source, output, config or process is modified.

## Saved data and plots

`result_mean_<MEAN>_std_<STD>/`: all per-scene metrics, initial-energy diagnostics,
means/population standard deviations, valid-scenario counts, settings/checkpoint
and source hashes, graph audit, paired scene identities and completion marker.
Undefined extra delay metrics are null/blank, not silently replaced by zero.
`combined_summary.csv/json` and `all_scenarios.csv` aggregate all25 cells.

Seven separate grouped-bar figures, PNG/SVG: average MCS EV charging revenue
(reference-image metric), success rate, FCS+MCS EV net profit, EV waiting time,
MCS idle time, FCS idle time, and all MCS movement cost. Standard deviations
are distinguished by hatch styles with legends `Deviation=8 kwh`, etc.
X label is exactly `Average residual electricity of EVs(kwh)`.

MCS average revenue = EV payments to all MCS /10 (gross revenue, not profit).
Global net profit keeps the original margin/cost accounting; FCS-to-MCS sales
are excluded. Success remains matched/(matched+failed), equal mean across scenes.
Statistical deviations across scenarios are saved in tables but not error bars,
to match the supplied grouped-bar reference. No result is fabricated from it.

Progress: `launch.json`, `suite.log`, `progress.json`, `logs/`.
Full completion: `completed.json`; errors: `failed.json`.

```sh
.venv/bin/python -B extended_results/xor_attention_candidate_cross_channel/electricity_distribution_sensitivity/prepare_scenes.py
.venv/bin/python -B extended_results/xor_attention_candidate_cross_channel/electricity_distribution_sensitivity/launch.py
```
