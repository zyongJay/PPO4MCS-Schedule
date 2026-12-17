# XOR-Attention verification — 2026-10-25

## CPU

9项单元/集成测试全部通过；最终版本复测耗时约7.5秒：

1. 相同seed下所有公共Actor/Critic权重与CPU随机数状态精确匹配均值XOR；均匀注意力输出在浮点容差内一致；每个编码器仅增加2048参数，无dropout。
2. 稀疏softmax按图和目标分段；权重和为1，跨图不泄漏；大score稳定；空邻域输出0，无NaN。
3. 对相同邻居，改变query可反转权重排序。
4. 首层B正/U负、第二层正边切换B/U及负边保持B/U路由正确；self单独拼接。
5. 同一步共享图只编码一次；不同图批处理与逐图结果一致。
6. 零Q/非零K不是死注意力：Q首步有梯度，更新后K有梯度。
7. train/eval前向一致、PPO replay校验、零辅助loss、loss恒等式、权重/优化器保存恢复及版本隔离。
8. 真实12步仿真与初始均值XOR对照的动作、业务/reward账本及GAE一致，共享图存储不按MCS重复。
9. 完整CPU入口短训2轮再续训第3轮，日志连续追加、checkpoint及六幅曲线生成；拒绝修改续训熵系数。

## RTX4090 GPU

两轮完整200步rollout，每轮独立执行一次PPO更新；此项验证使用1个epoch而非正式默认5个，不属于业务性能实验或长期速度benchmark。

| Episode | Decisions | Shared snapshots | Replay max error | PPO seconds | Peak allocated MiB | Peak reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1321 | 200 | 9.53674e-7 | 0.4213 | 630.66 | 746 |
| 2 | 1144 | 197 | 9.53674e-7 | 0.2608 | 588.36 | 746 |

- 第二轮是在注意力参数已更新后采集，仍通过rollout/update一致性校验；门限为2e-5。
- 两轮reward账本误差均0；辅助loss均0。
- GPU checkpoint和Actor/Critic优化器恢复成功，Actor参数逐项精确一致。
- 测试进程已自行退出，临时checkpoint已清理；未启动正式1500轮训练。
- 显存数据为PyTorch分配/保留峰值，不包含全部CUDA上下文，不能直接等同于nvidia-smi进程占用。

## 正式训练前的再次路由审查

- 独立AST核对首层两次aggregate和第二层四次aggregate的全部实参：首层正/负读取H0；第二层B正读取U、B负读取B、U正读取B、U负读取U。
- 另用非零Query实测四个路由的Query、Key及value，确认Query始终来自目标输出通道，Key/value始终来自XOR指定源通道，不会因初始零Query掩盖错误。
- 正负边分别建稀疏邻域；每次aggregate独立构建softmax分母，分段索引包含batch偏移，不跨符号、路由、目标或图归一化。
- 无新自环、无跨层B/U提前融合；第二层同时使用上一层B/U，self仍单独拼接到本通道独立W_B/W_U。
- 9项CPU测试再次全部通过；本次审查未发现需要修改模型或训练源码的路由问题。
- 正式配置核对：1500轮、seed42、200步、5epochs、batch512/microbatch128、local_outcome_v1、auxiliary_objective=none、success_coef=0。
- 审查通过后按用户要求启动正式GPU服务 `ppo-xor-attention-1500-20261025.service`，启动PID146474，输出 `results/formal/`；实际config.json与上述配置一致，服务active/running。此操作独立于前述临时GPU短验证。
- 已核对正式源码与source_snapshot哈希一致，并确认首个8轮/5epochs PPO更新完成：replay误差1.19209e-6，CUDA保留峰值748MiB；latest checkpoint与8行训练日志、第1次update一致。启动检查到此结束，不持续监测。
