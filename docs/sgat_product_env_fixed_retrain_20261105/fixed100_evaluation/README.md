# 乘法SGAT Best240：修复环境固定100场测试

评测重训练run `env_fixed_retrain_20261105_213505` 的best_model.pt（第240轮），使用原生product_attention.InferenceAgent和共享InferenceEngine，CPU greedy。seed4100–4199，每场200步；300EV、10MCS、5FCS；4个进程，每进程Torch单线程。

| 指标 | 字段 | 单位 |
| --- | --- | --- |
| 成功率 | charge_success_rate | 比例 |
| FCS+MCS总净收益 | total_ev_charging_net_profit | 元/场景 |
| FCS平均空闲时间 | avg_fcs_idle_time_min | 分钟/FCS |
| MCS平均空闲时间 | avg_mcs_idle_time_min | 分钟/MCS |
| MCS平均移动损耗 | avg_mcs_movement_cost | 元/MCS |
| MCS平均充电收益（销售收入） | avg_mcs_ev_charging_revenue | 元/MCS |
| EV平均绕行距离 | avg_ev_detour_distance_km | 公里/已匹配EV |
| EV平均等待时间 | avg_ev_charging_delay_min | 分钟/已匹配或失败EV |

移动损耗为全部实际移动能耗×购电单价/MCS数量，另存kWh和公里，不从净收益重复扣减。充电收益沿用此前图表销售收入口径，另存订单利润及运营净利润。等待时间不含行驶和充电。

每场核验初值哈希、首次电量、轨迹与此前修复环境XORSGAT固定100场一致，禁止reset二次正态采样和CSV读取。逐笔匹配保存实际位置和legacy绕行距离，要求两者相同；Actor权重保持不变。

启动预检查运行seed4100两次确认确定性，并另行核验原生训练入口与推理入口200步的观测、五维上下文、动作和物理状态一致。正式测试仅Actor，不计算Critic、训练奖励或梯度。

后台systemd服务独立运行，不实时监测指标。plan.json记录独立输出路径；launch.json记录实际服务名。完成后输出summary.csv/json、scenarios.csv、matching_events.csv、REPORT.md与completed.json；失败保留failed.json和日志。每场等权平均100场，标准差为场景总体标准差。此固定集曾用于比较，并非新盲测集。
