# 固定100场配对评测：旧Best880与新Best1500

两组模型都在修复后的同一环境运行：300EV、10MCS、5FCS；seed4100–4199，每场200步；CPU greedy、4个独立进程，每进程Torch单线程。

正式任务启动后由后台服务独立运行，无需实时监测。每场检查初值配对、轨迹对齐、首次电量保留、Actor权重不变，完成后自动汇总全部100场。

| 指标 | CSV字段 | 单位 |
| --- | --- | --- |
| 成功率 | charge_success_rate | 比例 |
| FCS+MCS总净收益 | total_ev_charging_net_profit | 元/场景 |
| FCS平均空闲时间 | avg_fcs_idle_time_min | 分钟/FCS |
| MCS平均空闲时间 | avg_mcs_idle_time_min | 分钟/MCS |
| MCS平均移动损耗 | avg_mcs_movement_cost | 元/MCS |
| MCS平均充电收益（销售收入） | avg_mcs_ev_charging_revenue | 元/MCS |
| EV平均绕行距离 | avg_ev_detour_distance_km | 公里/已匹配EV |
| EV平均等待时间 | avg_ev_charging_delay_min | 分钟/已终止EV |

“MCS平均充电收益”沿用此前comparison_among_models图的充电销售收入/辆MCS；额外保存平均订单利润及运营净利润。
“MCS平均移动损耗”按实际服务、空驶调度和补电行驶的移动能耗×购电单价/辆MCS计算，另存平均kWh和公里；不从净收益重复扣除。
EV平均绕行距离使用匹配时实际位置的几何新增距离，同时保存legacy旧口径及每笔匹配记录。EV平均等待时间只统计匹配/失败前等待，不含行驶与物理充电时间。

预检查已通过：seed4100两组模型均完成200步，8项指标有限，场景初值一致且无二次采样；两次重复结果确定；旧权重输出复现此前修复环境probe指标。

完成时写入summary.csv/json（全部均值及场景标准差）、comparison.csv（配对差值及95%区间）、paired_differences.csv、scenarios.csv（200条场景记录）、matching_events.csv及REPORT.md，最终以completed.json为完成标记。失败则保存failed.json和日志，不设置自动重启。

结果目录：/srv/AI_projects/zyongjay/PPO_v10/experiments/candidate_cross_channel_v1/results/xor_attention/env_fixed_retrain_20261105_150431/evaluations/fixed100_oldbest880_newbest1500_envfixed_20261105_192909
