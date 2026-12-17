# XOR-Attention latest1500: expanded300 fixed scenarios

Only seeds4200-4299 are newly evaluated on GPU; completed4000-4199 records are reused unchanged.
Same immutable latest1500 checkpoint, argmax,200 steps, local_outcome_v1, source and dataset checks.
New100 seeds overlap neither training nor validation; all300 exclude training seeds.
Separate284-scene split excludes validation seeds4000-4015.
Combined raw scenario and per-MCS ledgers are in combined_300/xor_attention_latest/.
Use scenario_seed as unique ID; episode is the original within-batch evaluation index.
Success is scene-mean success/(success+failure), not treating unresolved EVs as failures.
No other checkpoint is rerun. Do not compare the300-scene mean directly with200-scene controls.

| Split | Scenes | Success | Delay/min | Net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| previous_200 | 200 | 84.9512% | 6.1504 | 7741.11 | 5.7077 | 147.21/90.75 |
| additional_100 | 100 | 84.9897% | 6.1898 | 7779.37 | 5.7579 | 148.44/89.71 |
| all_300 | 300 | 84.9641% | 6.1636 | 7753.87 | 5.7244 | 147.62/90.40 |
| not_used_for_validation_284 | 284 | 84.9263% | 6.1816 | 7746.78 | 5.7315 | 147.88/89.98 |
