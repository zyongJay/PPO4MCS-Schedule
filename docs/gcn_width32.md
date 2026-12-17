# fresh GCN：新版节点特征与 32 维对照

## 模型与维度

GCN 继续独立实现于 `demo/agent_v15_gcn_fresh.py`，不调用历史 GCN 网络。
原始特征直接复用 `node_features_v15.py` 的 optimized v2 编码、schema 和 option 历史同步。

| 阶段 | 维度 |
| --- | --- |
| MCS / FCS / EV 原始特征 | 18 / 10 / 13 |
| 三套独立类型编码器 | 各自原始维度→32→32 |
| 两层无符号 GCN | 32→104→64 |
| Actor 的 MCS / EV 独立任务投影 | 各 64→32，再 L2 归一化 |
| Actor 候选关系偏置 | 3→32→1 |
| Actor Stay 评分 | 64→1 |
| Critic 候选关系编码 | 3→64→64 |
| Critic 候选编码 | MCS64 + EV64 + 关系64 = 192→64→64 |
| Critic 价值头 | 全局20 + MCS64 + 候选均值64 + 候选最大值64 = 212→128→128→1 |

Actor 和 Critic 分别持有独立图编码器。TopK 仍为 10，含额外 Stay 槽位。
聚合仍为 `SiLU(D^-1/2 (A+I) D^-1/2 H W)`：所有九种关系边取无符号二值并集，去重，只添加一次自环。
没有关系专属映射、注意力、正负双通道或 XOR 路由；两层对应两跳传播。

## 104 维中间层的理由

除传播层之外，输入编码和 Actor/Critic 读出均与新版 XORSGCN 对齐。
选择接近传播参数预算、且为 8 的倍数的中间宽度：

- XORSGCN 每个编码器的传播参数为 `2×64×32 + 2×96×32 = 10,240`。
- GCN 每个编码器为 `32×104 + 104×64 = 9,984`，无 bias。
- GCN Actor 19,331、Critic 80,545，总计 99,876；XORSGCN 总计 100,388，差约 0.51%。

104 不是任务维度，也不是额外通道。该设计控制了表示读出宽度与参数规模，但不表示两种聚合算子只有 XOR 路由这一处差异：无符号邻域归一化、自环和持续双表示等仍不同。

## 训练与兼容

入口为 `demo/train_v15_gcn_fresh.py`。不带参数的新训练默认 optimized v2 + width32。
默认新输出目录为 `training_results_v15_gcn_features_v2_d32`，避免覆盖历史结果。
也支持显式 `--output-dir`、`--checkpoint-dir`、`--artifact-suffix` 分开保存 checkpoint 和报告。

- `--gcn-dimension-profile width32`：32→104→64，任务维度 32。
- `--gcn-dimension-profile legacy`：旧 10→32→20，任务维度 10。
- 续训根据 checkpoint 自动恢复特征和维度配置，禁止跨特征或宽度续训。
- 历史 Python API 仍默认 legacy 特征和旧宽度；传 `node_features='optimized'` 时默认使用新版宽度。
- 新 checkpoint 保存 profile、完整维度、特征 schema 和实际聚合配置；历史 fresh GCN checkpoint 即使没有 profile 字段也按旧架构恢复。

训练继续复用与 XORSGCN 相同的 outcome reward、PPO、Lsuccess（权重 0.1）、未启用的 Lrank、固定 High、六幅曲线和业务统计。
禁用 PPO dropout、CPU 共享图存储、微批次、append 日志和每 10 次 update 的缓存释放均保持。

本次仅修改代码，不启动 GCN 训练，不修改现有 XORSGCN 训练进程。
验证使用合成图、手工状态和模拟采集器，检查梯度、概率重放、同嵌入下读出等价、checkpoint 与 CLI；不运行仿真。
