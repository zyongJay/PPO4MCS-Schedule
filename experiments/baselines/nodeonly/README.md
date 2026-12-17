# NodeOnly + PPO + local_outcome_v1

按照用户确认方案实现：MCS18维与候选EV13维的optimized属性分别经过类型MLP得到32维初始表示，直接送入任务头。
不执行XOR聚合、正负边消息、B/U拼接或几何辅助项；保留四项邻域数量统计，不宣称完全无邻域信息。

- Actor：独立MCS32维+剩余时间→33→32归一化；EV32→32归一化；logit=-平方距离/0.5+三维关系MLP偏置。
- Stay：读取MCS32维+时间，经33→1和4×sigmoid生成替代距离；初始化与主方法相同。
- Critic：独立节点MLP，保留20维全局状态和5维context，以及合法候选mean/max池化；value_head输入185维。
- Actor/Critic参数独立，分别5763/60705个参数；无dropout、共享编码器、边监督、utility/rank辅助项。
- 节点属性是原optimized字段和归一化公式；四项计数通过小块物理距离过滤直接计数，不生成或打包符号图。
- 复用当前候选顺序、Top-K=10（Stay+最多9个quasi）、安全掩码、固定High、补能、匹配和物理执行。

训练复用原local_outcome_v1 Engine的prepare/execute及奖励归属，替换初始化时的观测器；
PPO-clip、熵和独立Critic回归复用现有PPO-only实现。训练时仍计算完整局部reward与Serve内GAE。
Buffer每个step保存一份4080维节点属性，决策输入4081维（含寻址索引）；旧通用Buffer内的graphs/graph_id仅为存储字段名，实际无边。
正式测试使用独立物理Engine和Actor-only接口，不运行Critic、reward账本或PPO，不保存学习记录。

正式预算1500轮，seed42，训练场景42–1541；验证4000–4015，每80轮及末轮验证，
best按成功率0.001容差后比较系统净收益；保留latest和每40轮checkpoint。
8轮/update、5epochs、logical batch512/micro128、LR3e-4/5e-4、gamma.99、lambda.95、clip.2、entropy.01。
保留六幅训练曲线、训练/验证日志、源码快照、reward及业务事件账本，checkpoint保存优化器及CPU/CUDA/NumPy/Python随机状态。
正式测试固定4100–4199共100场景、每场景200步、argmax；best和latest分列，不根据测试集选择权重。

从`/srv/AI_projects/zyongjay/PPO_v10`运行：

```bash
.venv/bin/python -m unittest discover -s experiments/baselines/nodeonly -p test_nodeonly.py -v
.venv/bin/python experiments/baselines/nodeonly/train.py --device cuda
.venv/bin/python experiments/baselines/nodeonly/evaluate.py --device cuda --kind both
```

默认正式结果`results/formal/`，权重在其中`checkpoints/`；GPU短跑使用独立`results/gpu_review/`。
`launch.py`核实8轮完整GPU审查通过后，从头启动1500轮systemd用户服务，拒绝覆盖/重复启动。
服务名`ppo-nodeonly-1500-20261022.service`；stdout为`results/formal.stdout.log`，启动记录为`results/launch.json`。
长训练由用户服务管理器托管，关闭客户端不终止训练。

检查覆盖：200步输入与原特征逐项相同、动作/物理/奖励一致、固定输入不跨节点读取、Actor仅用剩余时间、
Actor/Critic分离、PPO更新两类节点MLP、无图构造、Actor-only无reward/Critic、保存恢复与连续训练权重精确一致。
测试和GPU审查结果见`results/VALIDATION.md`。不修改主模型冻结源码或历史权重。

2026-10-22已启动正式GPU服务，首次启动核查确认至少完成8轮、第1次PPO更新，latest checkpoint及六幅曲线均已生成。实时进度以formal.stdout.log及formal/training_log.csv为准；启动核查见results/startup_verified.json。
