# GAT-D3QN-original验收（2026-10-26）

当前模型标识为`gat_d3qn_original`，Q输入为735维。

11项单元/集成检查全部通过（约7.68秒），日志：`results/unittest_local_q_20261026.log`。

- Q输入为735维，与GAT-D3QN所有非编码器参数形状一致；使用同一forward、动作选择、Replay采样与Double-DQN TD更新函数。
- Encoder的forward、边处理及Attention类直接复用GAT-D3QN；仅输入投影为三类5维特征。
- 距离和能量裕量进入Q头；在删除邻接的构造案例中，修改非候选EV不改变Q输出，证明不存在全图表示直接展开的路径。正常图仍可通过邻居聚合传递信息。
- 默认Config除了reward以外与GAT-D3QN逐字段相等，gamma=0.99。Serve阶段的duration、discount、terminal和奖励延迟折扣与共同Replay.finish逐项相同。
- seed43完整200步、1313次决策，动作、TopK与物理状态对照共享训练执行器一致。
- makespan奖励定义、并行订单、reset匹配、失败处理及赴约估计保持原样。奖励和团队复制在每辆MCS轨迹内核对无丢失/重复。
- TD更新能改变GAT与V/A头，目标网络无梯度；检查点及Replay采样/优化器恢复后的下一次参数更新逐位一致。
- 历史v1检查点独立走legacy推理；当前训练加载器拒绝v1版本。实际旧latest检查点在修改前后同一批观测的动作一致。

RTX4090验收：训练42–49共8个完整场景（1600步），验证4000–4001；64次batch128/micro4 TD更新，Replay9535条，无辅助loss。参数量568587，TD MSE约185.0236，更新约19.40秒。短程指标只用于运行验收，不视作正式比较结果。

当前架构GPU检查点在CPU恢复成功；正式评测入口拒绝8轮短运行。213份源码与保存快照哈希一致。完整记录：`results/acceptance_local_q_gpu8_20261026/validation.json`。

修改模型时已核对历史475个结果文件未变；随后用户明确要求重置原formal目录，由当前训练覆盖其中训练、检查点和测试产物。GAT-D3QN196份、GAT-MAPPO212份、XORSGCN noprior187份源文件均未改动。

正式训练默认输出为`results/formal/`；本次按用户要求从头运行1500轮，覆盖原目录。模型及schema标识、输出路径的调整未改变已验收的网络或训练算法。
