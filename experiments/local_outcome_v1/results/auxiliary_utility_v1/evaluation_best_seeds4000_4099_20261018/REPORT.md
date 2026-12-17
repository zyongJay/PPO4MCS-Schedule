# Fixed scenarios4000–4099, checkpoint episode {'xorsgcn': 1360, 'gcn': 320}

Both RL checkpoints use exactly the same local-outcome reward/config/source. No fitting or updates.
RL actions: greedy argmax; Random: uniform over legal Low actions including Stay. Same fixed High/physics.
Reward: arithmetic mean across all MCS of undiscounted episode-local ledger return (not PPO/aux loss).
Seeds4000–4015 were reused fixed validation scenes;4016–4099 were not used for validation of these runs.

## all_100

| Policy | Success rate | EV delay/min | Operating net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| xorsgcn | 85.6498% | 6.0334 | 7833.2053 | 5.758248 | 149.05/91.40 |
| gcn | 85.6647% | 6.1612 | 7821.3595 | 5.495344 | 145.75/94.74 |

## reused_validation_16

| Policy | Success rate | EV delay/min | Operating net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| xorsgcn | 86.5470% | 5.7729 | 7963.6498 | 5.845290 | 147.19/96.25 |
| gcn | 86.6964% | 5.9482 | 7947.2991 | 5.471074 | 143.12/100.75 |

## not_used_for_validation_84

| Policy | Success rate | EV delay/min | Operating net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| xorsgcn | 85.4789% | 6.0830 | 7808.3588 | 5.741669 | 149.40/90.48 |
| gcn | 85.4682% | 6.2018 | 7797.3710 | 5.499967 | 146.25/93.60 |

Paired bootstrap intervals are in paired_differences.csv (scenario resampling, not training-seed uncertainty).
Provider counts include initial automatic matches; *_success_events in scenario CSV exclude that common initial baseline.
Full scenario metrics, per-MCS reward atoms and actual business/credit event logs are preserved per policy.
