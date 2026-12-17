# v15 XORSGCN / fresh GCN 原始节点特征 v2

日期：2026-10-16。仅优化观测输入，不改仿真、构图、候选动作、reward、loss 或聚合算子。

## 特征布局

每类节点末尾统一追加 4 项邻域统计。因此，下面的总维度包含这 4 项。

| 节点 | 原始维度 | 新维度 | 新布局（按顺序） |
|---|---:|---:|---|
| MCS | 14 | 18 | 位置 2、目标位移 2、电量 1、互斥运行状态 4、预计可用时间 1、任务结束预计电量 1、主动等待历史 1、当前 Serve 已用步数 1、无候选连续重规划次数 1、邻域统计 4 |
| FCS | 8 | 10 | 位置 2、空闲槽比例 1、三个排序后的槽位释放时间 3、邻域统计 4 |
| EV | 12 | 13 | 位置 2、下一步位移 2、电量 1、名义补电需求 1、quasi/IEV 状态 2、等待进度 1、邻域统计 4 |

完整字段顺序、尺度、语义记录于 `demo/node_features_v15.py:OPTIMIZED_SCHEMA`，训练配置和 checkpoint 均保存该 schema。

### 坐标和位移

位置采用 `(坐标 - 配置地图中心) / 配置地图跨度`；位移采用 `目标与当前位置差 / 相同地图跨度`。
两者均不硬裁剪。合法地图外位置不会压到同一个边界值。此改动统一用于三类节点，不修改真实坐标或距离计算。

### EV

- 下一路点严格对应现有 `iev_track_action()`：`track[track_index+1]`，不存在下一点则为当前位置；不读取更远的未来轨迹。
- 删除 charging/success/failed 三个状态位；活跃边和候选只涉及 quasi/IEV，保留两项有效阶段信息。已匹配/失败/普通 EV 的两项均为零，仍不参与活跃边。
- 等待进度为 `wait_time_steps / (MAX_WAIT_TIME_STEPS+1)`，当前即除以 5：活跃 IEV 最大 4/5，下次超时检查增至 5 时失败。这不是将业务等待上限改成 5。
- 电量、需求保留非负数值，分别除以 EV 容量与名义单次充电量尺度，不再裁掉合法的大需求差异。
- Critic 额外的 20 维全局输入保持宽度不变，仅将成功/失败比例修正为既有业务口径 `is_charged/(is_charged+fail_charge)`；不再依赖未被清空的 `charge_pos`。
- 不修改 `EV.finish_charging()`、`is_charged`、匹配事件或 reward 的成功定义。

### MCS

状态编码顺序为 `[空闲, 服务中, 补电中, 不可用]`，恰有一项为 1。
判定优先级为：故障/电量搁浅 → 补电 → 服务 → 空闲。两类不可用原因仍保留在仿真、日志及安全掩码中。

服务任务可用时间估计：

`max(MCS 到会合点时间, EV 到会合点时间) + 剩余充电时间`。

补电任务为 `MCS 到站时间 + 剩余补电时间`。已到达的一方行驶时间为 0。
任务结束电量估计为 `当前电量 - MCS 剩余行驶耗电 ± 剩余充/放电量`，服务取减、补电取加，结果限制在物理容量范围内。
空闲时为可用时间 0 和当前电量。不可用时编码时间 1、预计可用电量 0，并由不可用状态明确区分；异常缺失目标的 busy 状态也使用未知时间哨兵 1。
这些都是当前状态的读数/估计，不推进车辆，不承诺离散仿真中一定成功。

主动等待次数除以 10（与已有等待惩罚参考尺度一致）；Serve 已用步数、无候选重规划次数分别以配置的默认边界 12、3 为参考尺度，不裁剪计数。
option 历史来自采样器/评估器的实际阶段状态，不将 option ID、随机种子或未来结果作为输入。
每次策略读取前同步；新 Serve 计数归零；bootstrap 读取截断后下一次策略读取应见的历史。

2026-10-16 复审修正：新特征评估的 Serve 时长统一使用**经过的环境步数**，
包括 MCS 未参与决策的行驶/充电阶段。训练和新特征评估共用
`demo/serve_history_v15.py` 中的计时与阶段终止规则。
同一环境步的重复读取不累加时长；新阶段归零；超时、任务完成、不可用和
recharge-only 边界按训练侧同一优先级处理；已匹配任务不因旧无候选计数被提前结束。
评估从 checkpoint 配置读取 Serve/无候选边界，旧特征 checkpoint 的历史评估行为保持不变。
截断 bootstrap 若恰好遇到阶段结束，也使用下一次策略读取应看到的零历史，
不把已到期阶段的时长输入 Critic；仍在持续的阶段保留实际历史。
该修正只调整新特征 bootstrap 输入，不修改 rollout 的截断/终止标签或 reward。

### FCS 和时间尺度

每个槽位释放时间为 `被分配车辆的剩余到站时间 + 剩余充电时间`；空槽为 0。
包含 3 个槽位并排序，因此槽位编号置换不改变特征。
删除 occupied、busy、idle、最小/平均释放时间等冗余字段。

全部任务/槽位时间采用 `t/(t+T0)`，当前 `T0 = MAX_WAIT_TIME_STEPS * STEP_DURATION_MIN = 20 分钟`。
正常有限任务严格小于 1，长任务差异不被硬裁掉。

### 邻域数量

顺序为 `[quasi 数, IEV 数, 当前可用 MCS 数, 当前可用 FCS 槽位数]`。
按原有 6 个二值边矩阵计数，不增删边，不重复计算距离，不包含自身。
MCS 可用要求 idle、未补电、未故障、未搁浅；FCS 统计的是空闲槽位之和而非站点数。
分别使用 `log1p(count)/log1p(max_count)`，最大尺度为 `[300,300,10,15]`。
图外/无邻居的信息不会通过这些字段变成全局可见信息。

## 网络宽度与未改变的训练设置

- 原始特征优化最初保持 10 维通道；后续确认采用 32 维方案，当前新建 optimized XORSGCN 默认：节点编码 32 维、两层 B/U 路由、每通道 32 维、拼接输出 64 维、任务投影 32 维，Critic hidden 仍为 128。详见 [32 维完整维度流](xorsgcn_width32.md)。
- fresh GCN 已同步为 32→104→64，任务投影 32 维，Critic hidden 128；输入编码和下游读出宽度与新版 XORSGCN 一致。中间层 104 用于匹配传播参数预算，不代表双通道。详见 [GCN 32 维对照](gcn_width32.md)。
- 两款模型使用相同的原始特征与读出结构；GCN 保持两层无符号对称度归一化聚合，不增加符号路由。
- outcome reward、PPO、Lsuccess、关闭的 Lrank、TopK=10、固定 High、安全规则均不改。
- 保留禁用 PPO dropout、CPU 共享图 rollout、按需微批次展开、每 10 个 update 释放 CUDA 缓存、append 日志和原 6 图更新频率。
- 历史 v14/v15/v17 观测默认不变。共同 codec 仅增加可选 layout，默认仍解码旧格式。

## 使用和兼容

现有入口 `demo/train_v15_xorsgcn.py` 和 `demo/train_v15_gcn_fresh.py` 都支持：

- `--node-features auto`（默认）：新训练使用 optimized；续训按 checkpoint 自动选择，旧实验仍用旧特征。
- `--node-features optimized`：显式选 v2。
- `--node-features legacy`：复现实验旧输入。

直接使用 Python API 时，agent 构造函数仍默认 legacy，以免影响历史调用方；新输入需传
`node_features='optimized'`，此时 XORSGCN 未指定通道宽度即采用 32，GCN 未指定维度配置即采用 32→104→64。
legacy 默认仍为 10；专用 collector 会按 agent 的特征版本自动选择环境。
XOR 训练入口新增 `--graph-hidden-dim`，省略时按特征版本选 32/10，续训则自动使用 checkpoint 保存的宽度。
`--hidden-dim` 仍仅设置 Critic 价值头，不负责设置 B/U 通道宽度。
GCN 支持 `--gcn-dimension-profile width32|legacy`；省略时 optimized 默认 width32，legacy 特征默认旧 10→32→20，续训自动恢复 checkpoint 配置并拒绝跨宽度续训。

新训练选择 v2 且未显式指定其他输出目录时，分别使用：

`training_results_v15_xorsgcn_features_v2_d32`、`training_results_v15_gcn_features_v2_d32`。

显式选择 10 维 optimized XORSGCN 时仍使用 `training_results_v15_xorsgcn_features_v2`；其他非 10 维宽度追加 `_d宽度`，避免与已有 10 维实验混放。
显式选择 legacy 维度配置的 optimized GCN 保留 `training_results_v15_gcn_features_v2` 默认目录。

旧实验结果不覆盖。本次不启动正式训练。
Checkpoint 保存并严格核验完整特征 schema。`from_checkpoint()` 自动建立相应输入层；禁止把旧 checkpoint 直接续训成新特征版本。
已有固定场景入口也自动匹配新旧特征；v2 评估在 Low 读取前同步同一 option 历史，沿用原业务指标统计。
GCN 配对比较入口拒绝引用不同特征版本的 XOR 结果。后续公平对比需要两模型均使用 v2 并重新训练，不能将历史旧特征测试当成只改变路由的对照。

## 验证边界

`demo/test_verify_node_features_v15.py` 覆盖各特征数值、状态互斥、双方到达时间、补电后电量、槽位置换不变性、邻域计数、历史同步、schema guard、网络宽度和评估/短训练续训。
同时验证两款新特征模型的 PPO 回放误差小于 `2e-6`（CPU）、loss/梯度有限，Actor 图编码器能够被更新。
同一脚本策略在 seed 3000 完整运行 200 步，新旧输入下物理结果、reward、Low 决策、GAE 和辅助成功标签完全一致，边拓扑和候选也一致。

此一致性指环境/训练目标未变，**不是**承诺改进输入后重新训练的参数或业务结果与旧模型相同；新版的实际收益需要重新训练评估。

本次 Serve 时长修复后没有重新运行仿真。新增
`demo/test_verify_serve_history_v15.py` 使用手工状态记录和计数器检查忙碌邻居、
超时重置、同一步重复读取、缓存失效、配置传递及原始特征；禁止构造仿真 World。
前述完整场景验证记录属于修复之前，不作为本次训练/评估时长一致性的证据。
