# Greedy共享物理接口

GreedyEngine复用冻结RuleEngine的prepare/execute，不复制High、补电和动作执行逻辑。
CandidateIDAdapter通过原候选ID回调接口读取同一批合法TopK实体；该接口提供的uniform被完全忽略，
两种贪心策略都不随机采样动作，也不消耗全局随机流。没有额外观测张量或图计算。

检查覆盖紧急度与缺口的区别、空候选Stay、并列规则、TopK外大缺口不可选、随机流不变，
以及两款模型分别完整200步与原Engine下相同策略的物理命令/状态/阶段/业务指标逐项一致。
正式评测将观测、图、神经网络和reward账本入口设置为报错，确保没有这些额外工作。

```bash
.venv/bin/python -m unittest experiments.baselines.greedy_common.test_greedy -v
.venv/bin/python experiments/baselines/comparison/with_greedy_fixed100.py
```

后一命令完成两款规则的固定100场景测试，并将其与既有Nodeonly latest/Random/Static结果合并。
统一表位于comparison/results/fixed100_latest_with_greedy_seeds4100_4199_20261022；原三模型表保留。
