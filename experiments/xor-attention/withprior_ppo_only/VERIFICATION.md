# 2026-10-28 启动前验收

- 四项CPU测试通过，14.006秒：默认配置/参数、三类节点原生统计字段、
  原版rollout及PPO更新逐张量一致、真实入口保存续训及200步Actor-only推理一致。
- Actor21668、Critic82721参数；初始化与历史XOR-Attention完全相同，无Dropout。
- 三类节点四项统计逐列等于原生二值邻域计数的log1p归一化结果，全部类型均观察到非零值。
  不改动或替换_neighborhood_counts；若处于统计屏蔽上下文，则主动拒绝启动。
- 与noprior λ=0控制组仅切换四项统计开关；reward、维度、PPO/优化器配置及训练/验证种子相同。
- 历史formal、Attention noprior λ=0、均值XORSGCN noprior λ=0的训练源码指纹均保持不变。

GPU短验收（独立临时目录，不用于正式训练初始化）：

- `/tmp/xor-attention-withprior-ppo-gpu-pjG0qv/run`。
- 8轮各200步，8轮/update、5epochs、batch512/micro128；仅验证场景数临时改为1。
- 9667个Low样本；更新前logprob最大误差1.1920928955078125e-6。
- 峰值allocated639.6494MiB、reserved748MiB，此为短验收实测，不代表正式全程峰值。
- auxiliary_loss=0、auxiliary_coefficient=0、auxiliary_observed=0。
- PPO loss=-0.0038585292，entropy=1.4501830620，total=-0.0183603597，满足PPO−.01×entropy。
- 第8轮checkpoint版本及原生含统计特征schema校验通过，raw_feature_mask=none。

正式训练从头1500轮、seed42，恢复16个4000–4015验证场景；不使用4100–4199测试场景。
历史formal也是启用统计的λ=0，本次独立重训不覆盖历史，且相同种子不构成新的独立种子。
