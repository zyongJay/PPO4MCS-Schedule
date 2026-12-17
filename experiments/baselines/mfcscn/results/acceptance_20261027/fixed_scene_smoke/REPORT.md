# MFCSCN-LPPO (adapted)

Checkpoint: latest_model.pt; episode: 3; purpose: smoke.
Scenes: 4100–4101; steps per scene: 40.

| Metric | Mean | Population SD |
|---|---:|---:|
| charge_success_rate | 0.642857 | 0.023810 |
| total_ev_charging_net_profit | 1489.754269 | 181.280443 |
| avg_ev_charging_delay_min | 11.495536 | 1.599702 |
| avg_mcs_idle_time_min | 130.000000 | 8.500000 |
| avg_fcs_idle_time_min | 171.000000 | 8.000000 |
| mcs_cost | 41.064217 | 3.290712 |
| mcs_ev_charging_profit | 1091.080000 | 96.008333 |
| fcs_ev_charging_profit | 434.372785 | 82.113537 |
| mcs_nonservice_movement_cost | 35.698516 | 3.158574 |
| success_count | 29.000000 | 3.000000 |
| failure_count | 16.000000 | 0.000000 |
| no_outcome_count | 255.000000 | 3.000000 |
| mcs_success_count | 22.500000 | 1.500000 |
| fcs_success_count | 6.500000 | 1.500000 |
| active_unresolved_count | 232.500000 | 6.500000 |
| normal_ev_count | 22.500000 | 3.500000 |
| cumulative_reward | -10.957769 | 1.146096 |
| mean_workload_std | 0.273944 | 0.028652 |
| deployment_distance_km | 148.743816 | 13.160724 |
| forecast_mae | 0.176324 | 0.028020 |
| forecast_rmse | 0.256097 | 0.028321 |
| persistence_mae | 0.153846 | 0.003419 |
| persistence_rmse | 0.268988 | 0.003177 |
| deployments_fcs_1 | 90.000000 | 3.000000 |
| deployments_fcs_2 | 47.500000 | 7.500000 |
| deployments_fcs_3 | 29.500000 | 5.500000 |
| deployments_fcs_4 | 72.500000 | 11.500000 |
| deployments_fcs_5 | 20.500000 | 0.500000 |

All5 primary metrics and profit/cost accounting use the established baseline definitions.
FCS queue is statistical regional association; EV motion and physical service constraints are preserved.
