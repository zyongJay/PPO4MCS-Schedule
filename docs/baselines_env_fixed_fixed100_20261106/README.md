# 修复环境：四款基线Best / Latest顺序固定100场测试

执行顺序：GAT-MAPPO Best560 → Latest1500 → NodeOnly（4prior）Best1280 → Latest1500 → MFCSCN Best1360 → Latest1500 → SA-MADRL-M optimized Best1440 → Latest1500。全部checkpoint来自本次修复环境重训练，四个训练run均已完成1500轮。

seed4100–4199，每场200步，300EV、10MCS、5FCS；CPU greedy，各checkpoint之间串行，单checkpoint内4个独立CPU场景worker，每worker Torch单线程，不占用训练GPU。

每组先对seed4100执行两次确定性检查，并与其原生训练入口进行200步观测/动作/物理状态一致性检查。正式测试使用原生InferenceAgent/InferenceEngine，只Actor或SA的online Q，无训练奖励、Critic/target前向或梯度更新。NodeOnly使用注册的原始4prior版本。MFCSCN加载其本次RL训练目录冻结的新LightGBM预测器，核验metadata/model指纹，并保存预测误差诊断。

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

另存移动kWh、公里、平均订单利润及净利润、绕行旧口径和逐笔匹配明细。每场核验与已完成的修复环境XORSGAT固定100场初值一致，reset禁止二次正态采样和CSV读取，EV自身轨迹对齐，绕行新旧口径相同。移动损耗不从净收益重复扣减，等待不含行驶和充电。

plan.json保存全部来源、checkpoint指纹和独立输出目录。preflight_completed.json标志八组启动检查通过；launch.json保存实际systemd服务名和PID；status.json记录队列阶段。后台仅等待子进程完成，不实时轮询指标，不自动重启；失败保留日志并继续下一组。

每组结束生成summary.csv/json、scenarios.csv、matching_events.csv、REPORT.md及completed.json。全部完成后，在extended_results/comparison_among_models中生成八组统一摘要、800条逐场记录、Latest−Best配对差值与95%区间、来源副本及报告。具体集中汇总路径见plan.json的summary_output。
