# Greedy-gap

无需训练的确定性规则基线。在与现有模型相同的合法TopK内，选择EV.need_power最大的quasi。
该字段是仿真提供的行程电量缺口（kWh），不使用电池容量减剩余电量替代。
保留原紧急度TopK候选集：先安全过滤，最多9辆quasi；缺口并列时保留原TopK顺序。
有quasi就选择EV，无候选才Stay。High、补电、全局IEV匹配及物理执行完全共用原规则框架。
不训练、不构建模型观测/图、不运行神经网络、不计算或记录reward。

从PPO_v10运行：

```bash
.venv/bin/python experiments/baselines/greedy_gap/evaluate.py
```

正式测试为4100–4199共100个固定场景，每场景200步。
结果保存在本目录results/formal_business_v2_seeds4100_4199_20261022，
指标与Nodeonly/Random/Static完全一致，包括五个主指标、MCS cost合计及独立保存的净收益三项构成。
