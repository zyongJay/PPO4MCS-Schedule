# MFCSCN-LPPO (adapted)

Checkpoint: latest_model.pt; episode: 3; purpose: smoke.
Scenes: 4100–4100; steps per scene: 40.

| Metric | Mean | Population SD |
|---|---:|---:|
| charge_success_rate | 0.666667 | 0.000000 |
| total_ev_charging_net_profit | 1671.034712 | 0.000000 |
| avg_ev_charging_delay_min | 9.895833 | 0.000000 |
| avg_mcs_idle_time_min | 121.500000 | 0.000000 |
| avg_fcs_idle_time_min | 163.000000 | 0.000000 |
| mcs_cost | 37.773504 | 0.000000 |
| mcs_ev_charging_profit | 1187.088332 | 0.000000 |
| fcs_ev_charging_profit | 516.486321 | 0.000000 |
| mcs_nonservice_movement_cost | 32.539942 | 0.000000 |
| success_count | 32.000000 | 0.000000 |
| failure_count | 16.000000 | 0.000000 |
| no_outcome_count | 252.000000 | 0.000000 |
| mcs_success_count | 24.000000 | 0.000000 |
| fcs_success_count | 8.000000 | 0.000000 |
| active_unresolved_count | 226.000000 | 0.000000 |
| normal_ev_count | 26.000000 | 0.000000 |
| cumulative_reward | -9.811673 | 0.000000 |
| mean_workload_std | 0.245292 | 0.000000 |
| deployment_distance_km | 135.583092 | 0.000000 |
| forecast_mae | 0.148304 | 0.000000 |
| forecast_rmse | 0.227775 | 0.000000 |
| persistence_mae | 0.150427 | 0.000000 |
| persistence_rmse | 0.265811 | 0.000000 |
| deployments_fcs_1 | 87.000000 | 0.000000 |
| deployments_fcs_2 | 40.000000 | 0.000000 |
| deployments_fcs_3 | 35.000000 | 0.000000 |
| deployments_fcs_4 | 61.000000 | 0.000000 |
| deployments_fcs_5 | 20.000000 | 0.000000 |

All5 primary metrics and profit/cost accounting use the established baseline definitions.
FCS queue is statistical regional association; EV motion and physical service constraints are preserved.
