# 固定100场景业务测试

独立扩展评测入口，保留完成训练时的全部源码哈希、特征屏蔽和checkpoint。
仅加载Actor，使用原InferenceEngine；不构建Critic、reward账本或学习记录。

从PPO_v10运行：

```bash
.venv/bin/python -m unittest experiments.baselines.nodeonly.self_feature.evaluation.test_metrics -v
.venv/bin/python experiments/baselines/nodeonly/self_feature/evaluation/evaluate_fixed100.py --device cuda --kind both
```

默认latest1500与训练验证选定的best分别测试，均为4100–4199共100场景、每场景200步、argmax。
smoke只能取这100个种子的子集；不能作为正式结果。

结果位于self-feature/evaluations，含latest_scenarios.csv、best_scenarios.csv、summary.csv/json、
REPORT.md、manifest.json、completed.json。权重、训练源码、评测源码、数据哈希均核验。
初始场景与既有Static/Random正式结果及两个checkpoint之间配对核对。

五个主指标、收益三项独立分解和一个MCS cost合计的完整定义见manifest及基线TEST_PROTOCOL.md。
MCS cost只累计实际执行step中World提供的movement_energy_kwh×RC_PRICE，包含赴约、预调度、补电行驶；
不单独输出三类cost，不扣供给EV电量/补电购电，也不再从已有净收益中重复扣除。
等待时间为成功及失败EV的匹配前等待；空闲时间直接读取原仿真累计计数。
