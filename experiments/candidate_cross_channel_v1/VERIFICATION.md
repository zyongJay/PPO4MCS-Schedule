# 实现验收：2026-11-02

本次只实现与验证，不启动正式GPU训练，不复用验收产生的临时权重。
原XOR/乘法实验的训练代码、checkpoint和结果均未改动。

## 架构边界

- 当前candidate_supply_demand_v1 XOR-Attention为基准。
- 新增第二层MCS_B/EV_U、MCS_U/EV_B两个交互分支。
- 每组为两端独立32→32 SiLU投影，拼接两端/逐维乘积/绝对差，128→32 SiLU。
- 原266维评分输入逐数值保留，附加64维成为330维。
- Scorer330→64→32→1；Actor48645→65221参数，新增16576。
- Critic82721参数不变；两层XOR、原始特征/4统计、供需集合/注意力、完整5维上下文不变。
- 使用原Stay双token；padding新增交互为零，无效动作仍由原mask屏蔽。
- 不新增距离约束、候选标签、辅助loss、奖励项、图诊断或额外仿真。
- 单次Actor前向仅调用一次graph_encoder.stages，所有候选向量化处理。
- 现有权重和外部CPU RNG序列保持；新参数使用独立随机流，新增评分列非零。
  因新交互立即参与评分，不承诺新旧初始策略输出相同。

## CPU验证

共31项测试全部通过：

1. 新增test_interactions：12项，14.095秒。
2. 原candidate_supply_demand_v1读出及product_attention回归：16项，26.516秒。
3. 原numeric replay guard：3项，3.629秒。

覆盖：交互公式/有限梯度、输入330维、原266维特征逐数值相同、二层配对来源、
共享参数及初始化RNG、无Dropout/BatchNorm、Stay/padding及零梯度、候选排列等变、
EV重编号不变、混合场景batch隔离、XOR四种符号路径、空邻域安全、真实PPO更新、
新增参数进入优化器、零辅助项、短程训练保存/加载/续训、旧版checkpoint拒绝、
正式结果覆盖保护、完整200步训练/无reward推理动作/上下文/物理状态一致。

独立CPU短测（seed42，8step，2epochs，batch128/micro32）：

- Low样本45，共享图8。
- 更新前log-prob回放最大误差0。
- Reward对账误差0。
- 辅助loss=0、辅助观测数=0。
- PPO loss=-0.00005745043357213338。
- Entropy=2.1434890349706013。
- Actor total=-0.02149234525859356，符合PPO−0.01×Entropy。
- Critic loss=0.02071121181620078。

compileall通过。历史XOR196文件、乘法203文件指纹均与已完成训练配置一致。
新训练源码指纹202文件；模型版本、配置和权重形状独立，不允许误续训旧版。

用户授权正式启动时另加入独立launch.py，正式源码指纹相应为203文件。
launch.py只管理本实验的新建user service；不修改任何模型或训练算术。

## 后续训练

入口：`experiments/candidate_cross_channel_v1/train.py`。

预设结果：`experiments/candidate_cross_channel_v1/results/xor_attention/`，本次尚未创建正式结果目录。
继承原加速入口、共享图buffer、append日志、每10update清理CUDA缓存、六幅曲线和数值回放保护。
正式默认1500episodes/seed42，其余训练配置与基准相同。

本次未测GPU峰值显存或吞吐量，也未启动后台训练/自动跟进。
性能变化不能预先归因于XOR：新增16576参数与交互算子同属此次Actor改造。
