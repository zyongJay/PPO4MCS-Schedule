# 2026-10-29 启动前验证

已核对SGCN原文 https://arxiv.org/pdf/1808.06354 公式3–6。
本实验仅从最新XOR-Attention withprior λ=0切换为正边保留通道、负边交换通道的乘法路由；
不是原SGCN均值算子、激活函数或监督loss的完整复现。

5项CPU测试通过，11.762秒：

- 四种两跳路径++/--进入B，+-/-+进入U；通过3节点、关闭self贡献的数值测试核对。
- 第一层与原XOR逐数值一致；第二层非零Q/K下，四条路由的目标Query和源Key/Value逐项核对。
- 新旧模型Actor21668、Critic82721参数，state_dict所有初始化权重及初始化后Torch RNG严格相同。
- 实际PPO回放、梯度、稀疏不同图batch隔离、无辅助标签/损失、保存/续训及版本隔离通过。
- 训练与Actor-only推理完整200步的输入、动作、物理状态一致，实际观察到启用的统计特征。
- 历史withprior/noprior/formal训练源码指纹均未改变。

GPU验收：

- 临时路径`/tmp/sgcn-product-attention-gpu-MIeCeG/run`；正式训练不复用其权重。
- 8轮各200步、8轮/update、5epochs、batch512/micro128；仅验证场景数临时设为1。
- 9686个Low样本；更新前logprob最大误差9.5367431640625e-7。
- 峰值allocated635.2690MiB、reserved748MiB（短跑实测，不代表完整训练全程峰值）。
- auxiliary_loss/coefficient/observed均为0；total=-0.0178192914，
  PPO=-0.0034326682、entropy=1.4386623623，满足PPO−.01×entropy。
- 第8轮checkpoint严格加载，推理Actor的两层均为ProductAttentionLayer。

正式默认1500轮、seed42、原16个验证场景4000–4015；保留测试4100–4199。
run_experiment.py在训练成功后自动CPU argmax测试latest，与XOR控制组的CPU评估一致。
同场景baseline九项业务指标及product−XOR配对区间写入结果；只新测乘法模型。
