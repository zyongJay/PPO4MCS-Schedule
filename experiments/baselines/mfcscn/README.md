# MFCSCN-inspired：冻结预测器＋quasi动作＋MAPPO/local outcome v1

当前版本直接在本目录替换原FCS部署/负载均衡PPO版本。只复用原来训练完成的LightGBM；Actor、Critic和优化器重新初始化。正式训练不采集预测数据、不重新训练预测器。

## 输入与网络

- 原预测器仍为88维输入：6个物理时刻的14项站点统计，加位置、场景进度和有效历史比例。预测未来2步（10分钟）的5个站点负载，按FCS ID升序排列。
- 负载保持`(FCS对EV占用/预约槽位数＋关联未匹配IEV数)/3`；关联是统计用区域归属，不限制全局匹配。
- Actor的MCS输入19维：当前优化原始节点的前14项自身属性＋5维非负预测负载。候选EV使用原始节点前9项自身属性，附加Stay标记、距离比例、能量安全余量，候选张量`10×12`。
- 原节点末尾4项邻域统计不进入策略节点属性，也不构建图。冻结预测器保留它原有的区域统计、历史和参数；因此该基线具有人工统计及时间预测信息。
- MCS `19→32`、EV `9→32`，使用Nodeonly相同MLP结构。后续Actor/Critic直接继承Nodeonly的forward：32维距离打分、关系偏置、独立Stay分支；Critic合法候选mean/max池化、20维全局状态和5维context。
- Actor/Critic参数独立。LightGBM不在PyTorch网络或优化器内，不接收RL梯度。

## 动作、奖励与训练

当前正式训练入口使用`environment/local.py`，复用现有local outcome执行器及原物理World；不再使用FCS部署执行器。

- 动作严格为Stay＋最多9个合法quasi；先安全筛选，再按紧急度、距离及ID排序；补零槽位掩码屏蔽。
- 对齐固定High、Serve阶段边界、补电与全局匹配。选择quasi用于预调度，实际IEV服务仍由全局匹配器决定。
- 完整复用local outcome v1奖励账本的13项系数、局部贡献、失败责任、实际成本和主动等待/安全反馈。
- 延迟信用归原decision_id，按真实时间折扣，同MCS/Serve内GAE，阶段/场景终止bootstrap为0。
- 直接调用纯MAPPO更新：Actor PPO clip−0.01×熵，Critic 0.5×MSE；没有几何、预测重构、成功预测或排名辅助损失。
- 每个决策独立存储MCS输入和候选，包含当时冻结预测值。PPO更新不重新计算预测或读取未来轨迹。

| 设置 | 值 |
|---|---:|
| 正式episode/物理步数 | 1500 / 200 |
| 训练/验证/正式测试种子 | 42–1541 / 4000–4015 / 4100–4199 |
| episodes_per_update / epochs | 8 / 5 |
| minibatch / microbatch | 512 / 128 |
| Actor / Critic学习率 | 0.0003 / 0.0005 |
| gamma / GAE lambda | 0.99 / 0.95 |
| clip / entropy coefficient | 0.2 / 0.01 |
| 梯度裁剪 | 0.5 |
| 验证/周期检查点间隔 | 80 / 40轮 |

best按现有基线规则选择：验证成功率最大值0.001容差内再比较净收益；latest为最后更新。源代码、数据、预测模型及其metadata均保存哈希。保存两套优化器和随机数状态，支持更新边界续训，恢复时将未提交日志尾部备份后回滚。

## 保留预测器的兼容性

原文件`config.py`、`forecasting/collect.py`、`forecasting/statistics.py`、`environment/engine.py`、`environment/matcher.py`和`environment/physics/`是预测数据生成及特征语义的冻结依赖，继续保留以核对已有模型。它们不承担当前RL训练。

`forecasting/adapter.py`只适配共享仿真器与冻结快照中EV类不同造成的FCS槽位类型判断；统计公式、字段、归一化和模型哈希不变。每场景重建历史，每个物理步更新一次；短程验收也保持原200步进度归一化。在线记录预测MAE/RMSE及沿用当前负载的基线误差，评分只在未来目标真正发生后进行。

## 运行

在项目根目录执行：

```bash
experiments/baselines/mfcscn/train_all.sh --device cuda
# 只预览正式命令
experiments/baselines/mfcscn/train_all.sh --dry-run
# 验收，不使用正式测试种子
experiments/baselines/mfcscn/train_all.sh --smoke --device cpu --output-dir /srv/AI_projects/zyongjay/PPO_v10/experiments/baselines/mfcscn/results/smoke
# 同一训练更新边界续训
experiments/baselines/mfcscn/train_all.sh --device cuda --resume
```

预测器位于`results/full_training/forecaster/`，训练启动时复制到`results/full_training/ppo/forecaster/`供独立校验和推理。

新版RL覆盖原`results/full_training/ppo/`；旧训练目录须显式清理后启动，脚本本身不会隐式删除结果。训练输出：

- `ppo/training_log.csv`、`updates.csv`、`validation.csv`及逐场景验证记录。
- `ppo/credit_events.jsonl`、`business_events.jsonl`：奖励信用和真实业务事件。
- `ppo/checkpoints/`：initial、best、latest及周期检查点。
- `ppo/convergence_curves.png`：每次MAPPO更新生成的6面板训练曲线。
- `ppo/forecast_online_curves.png`：当前策略轨迹上预测误差与简单基线的比较。
- `forecaster/learning_curves.png`：已完成的原LightGBM学习曲线。

可以用`bash experiments/baselines/mfcscn/plot_training.sh`重绘当前曲线；默认训练中自动生成，不需要额外监控进程。

## 评测及比较边界

完成正式训练后运行：

```bash
.venv/bin/python -m experiments.baselines.mfcscn.evaluate --device cuda
```

默认latest，固定4100–4199这100个场景，每场景200步。只执行预测器和Actor，不构建Critic或奖励账本。沿用五项主指标、三项收益分量及MCS实际移动总成本；场景初始哈希与Static/Random逐一配对。

该版本称为MFCSCN-inspired/Forecast-MAPPO：借鉴预测辅助调度思路，使用当前quasi动作和local outcome目标，不再宣称保留原论文动作及奖励。相对XORSGCN还存在表示构建方式、历史信息和既定主模型几何辅助项等差异；本基线RL无辅助损失。
