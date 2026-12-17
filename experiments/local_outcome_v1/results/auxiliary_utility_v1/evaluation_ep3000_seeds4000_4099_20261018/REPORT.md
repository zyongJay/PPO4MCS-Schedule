# Fixed scenarios4000–4099, checkpoint episode 3000

Both RL checkpoints use exactly the same local-outcome reward/config/source. No fitting or updates.
RL actions: greedy argmax; Random: uniform over legal Low actions including Stay. Same fixed High/physics.
Reward: arithmetic mean across all MCS of undiscounted episode-local ledger return (not PPO/aux loss).
Seeds4000–4015 were reused fixed validation scenes;4016–4099 were not used for validation of these runs.

## all_100

| Policy | Success rate | EV delay/min | Operating net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| xorsgcn | 85.3916% | 6.0415 | 7802.4477 | 5.795399 | 149.91/89.81 |
| gcn | 85.6588% | 5.9301 | 7795.8641 | 5.683885 | 150.51/89.98 |

## reused_validation_16

| Policy | Success rate | EV delay/min | Operating net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| xorsgcn | 85.9911% | 5.7533 | 7870.4692 | 5.768212 | 149.69/92.19 |
| gcn | 86.2011% | 5.7040 | 7851.7438 | 5.717661 | 149.75/92.75 |

## not_used_for_validation_84

| Policy | Success rate | EV delay/min | Operating net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| xorsgcn | 85.2774% | 6.0964 | 7789.4912 | 5.800578 | 149.95/89.36 |
| gcn | 85.5555% | 5.9731 | 7785.2203 | 5.677452 | 150.65/89.45 |

Paired bootstrap intervals are in paired_differences.csv (scenario resampling, not training-seed uncertainty).
Provider counts include initial automatic matches; *_success_events in scenario CSV exclude that common initial baseline.
Full scenario metrics, per-MCS reward atoms and actual business/credit event logs are preserved per policy.
