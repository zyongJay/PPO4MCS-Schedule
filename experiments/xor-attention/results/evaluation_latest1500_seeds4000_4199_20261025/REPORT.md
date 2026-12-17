# XOR-Attention latest1500:200 fixed scenarios

Fresh GPU argmax inference, seeds4000-4199,200 steps, identical local_outcome_v1 reward.
No training, auxiliary labels or parameter updates. Other8 rows reuse completed GPU evaluations.
Checkpoint, dataset, shared training/physics sources and initial graph hashes verified.
Seeds4000-4015 were validation scenes; the separate184-scene split excludes them.
Success is scene mean of success/(success+failure), unresolved EVs excluded.
Net profit excludes FCS-MCS internal recharge sales and deducts MCS nonservice movement costs.
Reward/MCS is undiscounted Low ledger reward / all MCS; provider counts include initial matches.
XOR model training budgets1500; Mean-GCN3500. CIs measure scene, not training-seed uncertainty.

## all_200

| Model | Episode | Success | Delay/min | Net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| xor_attention_latest | 1500 | 84.9512% | 6.1504 | 7741.11 | 5.7077 | 147.21/90.75 |
| xorsgcn_ppo_only_best | 1500 | 85.2451% | 6.1255 | 7750.24 | 5.9303 | 147.96/90.83 |
| xorsgcn_ppo_only_latest | 1500 | 85.2451% | 6.1255 | 7750.24 | 5.9303 | 147.96/90.83 |
| xorsgcn_geometry_lambda001_best | 1500 | 85.2019% | 6.0660 | 7770.97 | 5.9322 | 147.70/90.97 |
| xorsgcn_geometry_lambda001_latest | 1500 | 85.2019% | 6.0660 | 7770.97 | 5.9322 | 147.70/90.97 |
| xorsgcn_geometry_lambda02_best | 320 | 84.9269% | 6.2629 | 7822.05 | 5.7706 | 145.24/92.64 |
| xorsgcn_geometry_lambda02_latest | 1500 | 84.7631% | 6.1262 | 7672.99 | 5.5466 | 148.64/88.78 |
| mean_gcn_ppo_only_best | 560 | 85.2711% | 6.1774 | 7800.67 | 5.9455 | 146.82/92.03 |
| mean_gcn_ppo_only_latest | 3500 | 85.0034% | 6.0540 | 7750.00 | 5.9003 | 150.45/87.65 |

| Contrast | Metric | Difference | Paired95% bootstrap CI |
| --- | --- | ---: | --- |
| xor_attention_latest-xorsgcn_ppo_only_best | charge_success_rate | -0.002939 | [-0.005088, -0.000700] |
| xor_attention_latest-xorsgcn_ppo_only_best | total_ev_charging_net_profit | -9.125750 | [-34.192493, +17.051778] |
| xor_attention_latest-xorsgcn_ppo_only_best | local_return_per_mcs | -0.222655 | [-0.324176, -0.119043] |
| xor_attention_latest-xorsgcn_ppo_only_latest | charge_success_rate | -0.002939 | [-0.005088, -0.000700] |
| xor_attention_latest-xorsgcn_ppo_only_latest | total_ev_charging_net_profit | -9.125750 | [-34.192493, +17.051778] |
| xor_attention_latest-xorsgcn_ppo_only_latest | local_return_per_mcs | -0.222655 | [-0.324176, -0.119043] |
| xor_attention_latest-xorsgcn_geometry_lambda001_best | charge_success_rate | -0.002506 | [-0.004614, -0.000405] |
| xor_attention_latest-xorsgcn_geometry_lambda001_best | total_ev_charging_net_profit | -29.855783 | [-56.021832, -4.182314] |
| xor_attention_latest-xorsgcn_geometry_lambda001_best | local_return_per_mcs | -0.224511 | [-0.316001, -0.131525] |
| xor_attention_latest-xorsgcn_geometry_lambda001_latest | charge_success_rate | -0.002506 | [-0.004614, -0.000405] |
| xor_attention_latest-xorsgcn_geometry_lambda001_latest | total_ev_charging_net_profit | -29.855783 | [-56.021832, -4.182314] |
| xor_attention_latest-xorsgcn_geometry_lambda001_latest | local_return_per_mcs | -0.224511 | [-0.316001, -0.131525] |
| xor_attention_latest-xorsgcn_geometry_lambda02_best | charge_success_rate | +0.000244 | [-0.001936, +0.002393] |
| xor_attention_latest-xorsgcn_geometry_lambda02_best | total_ev_charging_net_profit | -80.934477 | [-108.612701, -53.326725] |
| xor_attention_latest-xorsgcn_geometry_lambda02_best | local_return_per_mcs | -0.062947 | [-0.155684, +0.029965] |
| xor_attention_latest-xorsgcn_geometry_lambda02_latest | charge_success_rate | +0.001881 | [-0.000380, +0.004177] |
| xor_attention_latest-xorsgcn_geometry_lambda02_latest | total_ev_charging_net_profit | +68.119881 | [+41.207002, +94.771456] |
| xor_attention_latest-xorsgcn_geometry_lambda02_latest | local_return_per_mcs | +0.161015 | [+0.062236, +0.259678] |
| xor_attention_latest-mean_gcn_ppo_only_best | charge_success_rate | -0.003198 | [-0.005683, -0.000628] |
| xor_attention_latest-mean_gcn_ppo_only_best | total_ev_charging_net_profit | -59.553423 | [-88.375803, -30.431693] |
| xor_attention_latest-mean_gcn_ppo_only_best | local_return_per_mcs | -0.237816 | [-0.341659, -0.128960] |
| xor_attention_latest-mean_gcn_ppo_only_latest | charge_success_rate | -0.000522 | [-0.002603, +0.001620] |
| xor_attention_latest-mean_gcn_ppo_only_latest | total_ev_charging_net_profit | -8.889634 | [-33.126338, +16.684231] |
| xor_attention_latest-mean_gcn_ppo_only_latest | local_return_per_mcs | -0.192664 | [-0.291218, -0.093247] |

## not_used_for_validation_184

| Model | Episode | Success | Delay/min | Net profit | Reward/MCS | MCS/FCS successes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| xor_attention_latest | 1500 | 84.8918% | 6.1772 | 7729.07 | 5.7171 | 147.57/90.12 |
| xorsgcn_ppo_only_best | 1500 | 85.1381% | 6.1570 | 7734.78 | 5.9260 | 148.11/90.28 |
| xorsgcn_ppo_only_latest | 1500 | 85.1381% | 6.1570 | 7734.78 | 5.9260 | 148.11/90.28 |
| xorsgcn_geometry_lambda001_best | 1500 | 85.1114% | 6.0910 | 7758.76 | 5.9301 | 147.70/90.62 |
| xorsgcn_geometry_lambda001_latest | 1500 | 85.1114% | 6.0910 | 7758.76 | 5.9301 | 147.70/90.62 |
| xorsgcn_geometry_lambda02_best | 320 | 84.8458% | 6.2887 | 7810.41 | 5.7953 | 145.39/92.18 |
| xorsgcn_geometry_lambda02_latest | 1500 | 84.7314% | 6.1370 | 7665.33 | 5.5612 | 148.89/88.36 |
| mean_gcn_ppo_only_best | 560 | 85.1609% | 6.2112 | 7785.94 | 5.9421 | 146.93/91.52 |
| mean_gcn_ppo_only_latest | 3500 | 84.9450% | 6.0659 | 7736.92 | 5.9162 | 150.79/87.05 |

| Contrast | Metric | Difference | Paired95% bootstrap CI |
| --- | --- | ---: | --- |
| xor_attention_latest-xorsgcn_ppo_only_best | charge_success_rate | -0.002463 | [-0.004764, -0.000167] |
| xor_attention_latest-xorsgcn_ppo_only_best | total_ev_charging_net_profit | -5.711251 | [-32.594932, +20.864972] |
| xor_attention_latest-xorsgcn_ppo_only_best | local_return_per_mcs | -0.208912 | [-0.316003, -0.103142] |
| xor_attention_latest-xorsgcn_ppo_only_latest | charge_success_rate | -0.002463 | [-0.004764, -0.000167] |
| xor_attention_latest-xorsgcn_ppo_only_latest | total_ev_charging_net_profit | -5.711251 | [-32.594932, +20.864972] |
| xor_attention_latest-xorsgcn_ppo_only_latest | local_return_per_mcs | -0.208912 | [-0.316003, -0.103142] |
| xor_attention_latest-xorsgcn_geometry_lambda001_best | charge_success_rate | -0.002197 | [-0.004370, -0.000056] |
| xor_attention_latest-xorsgcn_geometry_lambda001_best | total_ev_charging_net_profit | -29.687417 | [-56.927505, -3.400435] |
| xor_attention_latest-xorsgcn_geometry_lambda001_best | local_return_per_mcs | -0.213024 | [-0.308019, -0.115967] |
| xor_attention_latest-xorsgcn_geometry_lambda001_latest | charge_success_rate | -0.002197 | [-0.004370, -0.000056] |
| xor_attention_latest-xorsgcn_geometry_lambda001_latest | total_ev_charging_net_profit | -29.687417 | [-56.927505, -3.400435] |
| xor_attention_latest-xorsgcn_geometry_lambda001_latest | local_return_per_mcs | -0.213024 | [-0.308019, -0.115967] |
| xor_attention_latest-xorsgcn_geometry_lambda02_best | charge_success_rate | +0.000459 | [-0.001758, +0.002773] |
| xor_attention_latest-xorsgcn_geometry_lambda02_best | total_ev_charging_net_profit | -81.341173 | [-110.375193, -51.953169] |
| xor_attention_latest-xorsgcn_geometry_lambda02_best | local_return_per_mcs | -0.078184 | [-0.172846, +0.018592] |
| xor_attention_latest-xorsgcn_geometry_lambda02_latest | charge_success_rate | +0.001604 | [-0.000795, +0.004024] |
| xor_attention_latest-xorsgcn_geometry_lambda02_latest | total_ev_charging_net_profit | +63.742541 | [+36.946274, +91.085614] |
| xor_attention_latest-xorsgcn_geometry_lambda02_latest | local_return_per_mcs | +0.155835 | [+0.052301, +0.262483] |
| xor_attention_latest-mean_gcn_ppo_only_best | charge_success_rate | -0.002691 | [-0.005207, -0.000023] |
| xor_attention_latest-mean_gcn_ppo_only_best | total_ev_charging_net_profit | -56.874569 | [-87.032654, -26.342344] |
| xor_attention_latest-mean_gcn_ppo_only_best | local_return_per_mcs | -0.224984 | [-0.333668, -0.114112] |
| xor_attention_latest-mean_gcn_ppo_only_latest | charge_success_rate | -0.000532 | [-0.002727, +0.001677] |
| xor_attention_latest-mean_gcn_ppo_only_latest | total_ev_charging_net_profit | -7.848373 | [-33.559506, +17.808525] |
| xor_attention_latest-mean_gcn_ppo_only_latest | local_return_per_mcs | -0.199091 | [-0.302654, -0.095392] |

