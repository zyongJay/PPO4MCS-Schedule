# GAT-D3QN-original：保留原文观测与奖励思想的充电场景适配

参考：Cheng Zhan 等，*Joint UAV Placement and Dependent Task Offloading in Multi-UAV MEC Networks: A Graph Attention Enhanced DRL Approach*，DOI 10.1109/TMC.2025.3628608，式39–41、47–49、50–54。

用户要求在独立目录保留原文观测和reward设计思想，动作继续采用当前合法筛选与TopK；原有 `gat_d3qn` 的实现及结果不覆盖。本目录不是原作者代码，也不是原文UAV任务DAG/JSPO的完整复现。用户已选择纯TD损失，因此GAT端到端接受TD梯度，不加图/特征重构或其他辅助损失。

## 观测：四项属性＋执行状态＋关系图

每个节点输入5维：`[workload, transport, in_degree, out_degree, status]`。对应原文的计算量、输出数据量、入度、出度，以及另行给出的动态任务状态。三类实体各有独立5→64投影，接两层64维无符号GAT。

| 项 | 充电场景定义 | 固定归一化 |
|---|---|---|
| workload | EV：需求电量÷EV充电功率；MCS：当前服务/补电剩余分钟；FCS：占用槽位剩余充电分钟之和 | ÷1000分钟 |
| transport | 与该节点相连的MCS–EV、FCS–EV、MCS–FCS跨类型物理边的距离×单位行驶能耗后求和；同类型竞争边不增加此项 | ÷当前单次最大EV充电量 |
| in_degree | 当前关系图入度，不含自环 | ÷314 |
| out_degree | 当前关系图出度，不含自环 | ÷314 |
| status | EV：未安排−1、FCS服务0、MCS服务1；另有失败−2、无需充电−3。MCS：空闲−1、服务EV 0、向FCS补电1、失效−2。FCS：全空−1、部分占用0、全满1 | 原数值 |

`transport`是对原文“输出/传输负担”的移动能耗类比，是观测代理量，不是实际成本账本，也不是预测未来轨迹。MCS–EV取双方完整间距，不能视作实际单方赴约能耗。

A仍取当前3km物理邻接的无符号并集。它表达服务和竞争关系，不是DAG，不编造前置任务依赖。双向边使入度、出度相等；保留两个槽位以明确对应原文设计。GAT内部另加自环。

本版本主动使用度数结构特征，区别于此前屏蔽的四种分类型邻域计数；不读取原18/10/13维优化特征，不输入电量、坐标、等待、紧急度或四种邻域计数的额外副本。合法筛选及TopK仍会依法使用原有安全与紧急度规则。

Q主干读取全部315个节点的GAT表示（固定节点顺序展开）、当前MCS表示，以及TopK候选EV表示和Stay标记。候选索引只用于查找对应表示；额外的候选距离/能量裕量字段不进入网络。有限场景另保留剩余时间标量。主干为512→256→128→128，Dueling头输出10个Q值。因为读取全图，参数量约1088万，与原适配版不同。

这仍是参数共享的逐MCS独立D3QN，同一物理步同时执行动作。它没有复现原文逐子任务的集中式联合调度器，也不包含JSPO。有限维观测不宣称完全刻画充电环境的马尔可夫状态。

## Reward：已安排服务的完工时刻增量

新订单匹配成功时，只使用匹配当下的可观测状态，冻结其预测完成时刻（单位分钟）：

- FCS：`F_i = 5*current_step + EV赴站时间 + 剩余充电时间`。
- MCS：`F_i = 5*current_step + max(EV赴约时间, MCS赴约时间) + 剩余充电时间`。

按实际移动速度估计连续行驶时间，已经到达者赴约时间为0。FCS已分配独立槽位，不额外虚构排队。后续不因时钟推进、充电进度或订单离开图而修改这个已冻结F_i。

`T = max(F_i for 已匹配服务订单)`，空集为0；物理步奖励严格是 `r = T_before - T_after`。并行新订单不延长T时奖励为0，延长T时奖励为负。没有新安排时奖励为0，而不是每步固定−5。reset阶段已有匹配初始化T，不计作策略奖励；无折扣全局回报严格等于 `T_initial-T_final`。

不运行local_outcome_reward账本、反事实匹配、成功/失败奖励、收益奖励、主动等待惩罚或安全惩罚。失败/未服务订单不增加T；场景末不加补偿惩罚，也不补一个虚拟完工时刻。**因此它可能偏好少安排订单，不能等价于最大化充电成功率，也不能称为全部EV真正完成充电的makespan。**这是在当前动态、允许失败的环境中保留原文目标结构的已知限制，不靠隐含outcome项修补。

每个MCS在相邻两次自身决策之间接收相同的全局团队奖励；不除以动作数，也不把复制的团队奖励当作可加的局部信用。某辆MCS首次决策前的团队奖励不回填给未来动作。跨越服务、忙碌和补电间隔，使用 `gamma^实际间隔` 的SMDP Double-DQN目标；仅场景结束终止bootstrap，不在Serve边界截断。回放保存原始图，采样时重新编码。

## 训练及评测

从 `/srv/AI_projects/zyongjay/PPO_v10` 运行：

```bash
.venv/bin/python -m unittest experiments.baselines.gat_d3qn_original.test_original -v
.venv/bin/python -m experiments.baselines.gat_d3qn_original.train --device cuda
.venv/bin/python -m experiments.baselines.gat_d3qn_original.evaluate --device cuda
```

正式训练1500轮，种子42–1541，每场景200步；验证4000–4015，测试4100–4199。默认Adam 0.001、batch128/micro4、回放50000、warmup1024、每8场景64次TD更新、epsilon 1→0.05/50000物理步、目标软更新0.005。gamma采用原文0.9（适配版gat_d3qn为0.99）；应用于当前物理步间隔，时间定义仍有场景差异。

best按固定验证场景平均无折扣makespan回报最大选择，不混入成功率或收益，允许初始模型保持best。latest为最新训练状态，含回放、优化器、目标网络和RNG，可精确续训。源码、配置、数据哈希与快照均保存。

正式结果位于本目录 `results/formal/`；训练日志为 `results/formal_training_20261025.log`。固定100场景评测默认仅latest，沿用既定五项业务指标、三项收益分量和MCS移动成本合计，推理不计算reward。

用户已授权两个模型依次训练：`train_pair.py` 先运行原 `gat_d3qn`，正常完成1500轮后启动本版本；第一项失败则停止队列并记录原因。状态文件为 `results/sequential_formal_20261025.json`。此队列不自动启动正式100场景评测。
