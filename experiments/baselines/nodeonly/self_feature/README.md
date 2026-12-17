# NodeOnly: self-feature

隔离的四项邻域统计屏蔽实验。MCS18维、EV13维输入的最后四列均固定为零：
neighbor_quasi、neighbor_iev、neighbor_available_mcs、neighbor_available_fcs_slots。
屏蔽发生在观测构建时，Actor/Critic、rollout、验证和Actor-only测试一致生效。
不计算这四项统计，不缩减输入维度，不修改网络、参数初始化、其他特征或候选动作。
Critic继续使用原有集中式状态；候选合法性和TopK继续使用物理环境。这不是删除所有外部信息的实验。

代码通过独立进程内的临时绑定复用原训练器，退出上下文时恢复；原正式训练和XOR冻结源码均不编辑。
checkpoint使用独立version/schema，禁止误载有统计特征的原checkpoint；训练从seed42重新初始化。

结果：`../results/self-feature/`，1500轮、200步、8轮/update、5epochs、batch512/micro128，
LR3e-4/5e-4、gamma.99、GAE lambda.95、clip.2、entropy.01。
训练种子42–1541，验证4000–4015，每80轮，正式测试4100–4199共100场景。
保留local_outcome_v1、固定High/补能、合法筛选、TopK=10及无Dropout设置。

从PPO_v10运行：

```bash
.venv/bin/python -m unittest experiments.baselines.nodeonly.self_feature.test_self_feature -v
.venv/bin/python experiments/baselines/nodeonly/self_feature/train.py --device cuda
.venv/bin/python experiments/baselines/nodeonly/self_feature/evaluate.py --device cuda --kind both
```

GPU短跑在独立目录完成8轮完整训练/1次PPO更新后，`launch.py`启动正式用户服务，
正式训练不加载短跑权重。`self-feature/checkpoints`保留initial/best/latest及每40轮权重，
`training_log.csv`、`validation.csv`、`convergence_curves.png`记录进展，`stdout.log`记录标准输出。
