# GAT-MAPPO验收记录（2026-10-26）

8项单元/集成检查全部通过，约24.3秒，日志：`results/unittest_20261026.log`。

1. Actor/Critic使用的编码器类型均直接等于GAT-D3QN的Encoder，各自独立实例；构建新Agent期间禁止构造XOR编码器，仍可正常初始化。
2. Actor.forward、Critic.forward、Agent.decide、distribution，以及MAPPO Buffer与PPO update均直接复用原函数/类。非图任务头所有参数形状与原XOR任务头一致；加载相同任务头权重、输入相同图嵌入后，Actor和Critic输出逐位相同。
3. seed42完整200步、1332次决策，与仅屏蔽四项统计的原local_outcome环境逐步比较：观测、候选、掩码、全局状态、context、动作、价值输出、物理状态、业务事件及reward账本均一致。
4. 延迟信用折扣、相邻决策实际间隔、Serve内GAE和阶段边界零bootstrap通过构造案例核验。
5. 短轨迹PPO更新能改变Actor/Critic两套GAT及后续任务头参数；两个优化器独立，辅助损失为0。
6. Actor-only推理与训练执行器的贪心策略物理状态一致；推理不初始化reward或Critic。检查点schema与D3QN隔离。
7. CPU连续训练与中断续训的最终Actor/Critic权重逐位一致；正式评测拒绝未完成1500轮的短运行。
8. 默认MAPPO超参数和reward配置逐项等于XORSGCN noprior参考；训练/验证与4100–4199测试种子隔离。

GPU验收使用RTX4090，训练42–49共8个完整场景（1600物理步），验证4000–4001；未使用正式测试种子。使用默认epochs5、minibatch512、microbatch128，完成一批MAPPO更新：

| 项目 | 结果 |
|---|---:|
| Actor / Critic参数量 | 15684 / 76737 |
| rollout重放log-prob最大误差 | 1.4305e-6 |
| Critic更新前 / 后MSE | 0.098699 / 0.072973 |
| 辅助损失 | 0 |
| PPO更新时间 | 12.33秒 |
| GPU峰值分配 / 保留 | 1147.17 / 1202 MiB |

GPU检查点可在CPU恢复为Actor-only推理实例。验收源码212份与保存快照哈希相同；正式评测入口拒绝该8轮运行。机器可读记录：`results/acceptance_gpu8_20261026/validation.json`。

冻结源文件和配置复核通过：XORSGCN formal183份、noprior187份、GAT-D3QN196份、GAT-D3QN-original198份、Handcrafted194份、Nodeonly187份均保持不变。本次只有gat-mappo目录新增文件，尚未开启1500轮正式训练。
