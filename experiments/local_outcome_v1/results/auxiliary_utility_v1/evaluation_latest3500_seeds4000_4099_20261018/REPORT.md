# Fixed scenarios4000–4099, checkpoint episode 3500

Both RL checkpoints use exactly the same local-outcome reward/config/source. No fitting or updates.
RL actions: greedy argmax; Random: uniform over legal Low actions including Stay. Same fixed High/physics.
Reward: arithmetic mean across all MCS of undiscounted episode-local ledger return (not PPO/aux loss).
Seeds4000–4015 were reused fixed validation scenes;4016–4099 were not used for validation of these runs.

## all_100

| Policy | Success rate | EV delay/min | Operating net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| xorsgcn | 85.2672% | 6.0091 | 7816.7524 | 5.711178 | 150.44/88.94 |
| gcn | 85.2345% | 6.0172 | 7779.1232 | 5.318163 | 150.27/89.02 |

## reused_validation_16

| Policy | Success rate | EV delay/min | Operating net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| xorsgcn | 85.6497% | 5.8045 | 7871.5316 | 5.376136 | 148.31/92.62 |
| gcn | 85.5221% | 5.9120 | 7819.8804 | 5.232588 | 148.06/92.50 |

## not_used_for_validation_84

| Policy | Success rate | EV delay/min | Operating net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| xorsgcn | 85.1943% | 6.0481 | 7806.3182 | 5.774995 | 150.85/88.24 |
| gcn | 85.1797% | 6.0373 | 7771.3599 | 5.334463 | 150.69/88.36 |

Paired bootstrap intervals are in paired_differences.csv (scenario resampling, not training-seed uncertainty).
Provider counts include initial automatic matches; *_success_events in scenario CSV exclude that common initial baseline.
Full scenario metrics, per-MCS reward atoms and actual business/credit event logs are preserved per policy.
