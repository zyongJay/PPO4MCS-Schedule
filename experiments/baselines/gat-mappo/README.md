# GAT-MAPPO：替换XOR路由与图编码器，保留现有MAPPO

本目录对应用户要求的 `experiments/baselines/gat-mappo/`。模型标识为 `gat_mappo`，目录中的连字符通过Python的模块加载支持；可使用下方文件入口或 `python -m experiments.baselines.gat-mappo.train`。

## 替换边界

Actor和Critic各自独立实例化 **`experiments.baselines.gat_d3qn.model.Encoder`**，直接复用该类，不另写一套GAT。三类原始特征先分别18/10/13→64，再经过两层单头64维GAT；注意力为Sigmoid(LeakyReLU)、邻域softmax及加权ReLU消息。六类物理关系合并为无符号双向边并添加自环。没有XOR正负消息路由，也不构造XOR编码器。

GAT输出每个节点64维，与XORSGCN输出接口相同。保留后续任务头：

- Actor：MCS表示64维＋剩余时间→65→32；候选EV 64→32；归一化距离得分、关系偏置和独立Stay分支保持原样。合法动作掩码与Categorical采样保持原样。
- Critic：相同候选编码、掩码均值/最大值池化，仍读取20维全局状态和5维context；value head输入仍为217维。
- Actor/Critic独立参数、独立优化器；同一组Actor参数在各MCS之间共享。没有D3QN的Q主干、回放、epsilon或目标网络。

`Actor.forward`、`Critic.forward`、`Agent.decide`和`Agent.distribution`直接继承 `local_outcome_v1/lo_model.py` 的实现。任务头构造保持相同层、参数形状、激活和初始化规则；编码器变化会改变全局随机数消耗，因此不宣称同一seed下所有任务头初始数值也相同。测试通过加载相同任务头参数与相同嵌入，逐项验证输出完全一致。

采样使用GAT-D3QN已有的noprior物理/奖励执行器，同时传入原 `po_rollout.Buffer`，复用完整的Serve内GAE及经验批处理。PPO更新直接使用原 `po_ppo.update`。原MAPPO的clip、entropy、价值损失、优势标准化、梯度裁剪和调度频率不改。

## 观测、奖励与辅助损失

沿用当前baseline口径：

- 原始特征MCS18、FCS10、EV13，四项统计置零：MCS[14:18]、FCS[6:10]、EV[9:13]。图编码前观测与XORSGCN **noprior** 及gat_d3qn一致。
- 同一合法筛选、安全判断及紧急度TopK：Stay＋最多9个quasi，补零并掩码；候选EV索引、Stay、距离比例及能量裕量保持原样。
- 同一固定High、补电、全局匹配器、运动、充电功率、费用及FCS槽位规则。
- 同一 `local_outcome_reward v1` 账本及全部13项系数；延迟事件归原decision_id，gamma按实际时间间隔计算，同一MCS/Serve内GAE，Serve结束或场景结束零bootstrap。

按照既定baseline无辅助损失约定，使用纯MAPPO：

`L_actor = L_PPO_clip - entropy_coef * entropy`

`L_critic = 0.5 * mean((V - same_Serve_GAE_return_target)^2)`

几何、重构、成功预测、排序损失均关闭。原XORSGCN edge_geometry_v1的lambda0.01是额外图监督，并不属于reward或MAPPO主损失；若直接与该版本比较，需注明这个loss差异。若要仅归因于图编码器，需要使用同观测的PPO-only XORSGCN作为严格对照。

## 默认训练配置

默认1500轮，训练种子42–1541；验证4000–4015；正式测试只用4100–4199，每场景200步。以下MAPPO参数与XORSGCN noprior正式训练配置一致：

| 配置 | 值 |
|---|---:|
| episodes_per_update / epochs | 8 / 5 |
| minibatch / microbatch | 512 / 128 |
| Actor / Critic学习率 | 0.0003 / 0.0005 |
| gamma / GAE lambda | 0.99 / 0.95 |
| PPO clip / entropy_coef | 0.2 / 0.01 |
| max_grad_norm | 0.5 |
| 验证 / 检查点间隔 | 80 / 40轮 |

best按原验证规则：成功率最大值0.001容差内再比较净收益。保存latest、best、周期检查点、优化器与RNG、源快照/哈希、轨迹数据哈希及训练日志。latest支持批次边界精确续训。

从 `/srv/AI_projects/zyongjay/PPO_v10` 运行：

```bash
.venv/bin/python -m unittest experiments.baselines.gat-mappo.test_gat_mappo -v
.venv/bin/python experiments/baselines/gat-mappo/train.py --device cuda
.venv/bin/python experiments/baselines/gat-mappo/evaluate.py --device cuda
```

正式训练输出默认为本目录 `results/formal/`，固定100场景评测默认仅latest，要求已完成1500轮约定训练。推理只加载Actor，不构建Critic、reward或优化器；沿用五项主指标、三项收益分量及MCS实际移动成本合计。

短程验收只使用训练/验证范围内场景，不使用正式测试100个种子。新模型实现、训练和评测结果均限制在本目录；原GAT-D3QN、XORSGCN及其他baseline代码/结果保持原样。当前实现阶段不自动开启1500轮正式训练。
