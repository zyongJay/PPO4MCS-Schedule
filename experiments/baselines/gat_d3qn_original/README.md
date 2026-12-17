# GAT-D3QN-original

按用户2026-10-26的新要求，当前实现只在**原始节点特征和reward设计**上区别于`gat_d3qn`。网络输入/读出、GAT聚合、Dueling主干、Double-DQN更新、折扣和Serve边界、训练预算及best选择规则均对齐。

原文参考：Cheng Zhan等，*Joint UAV Placement and Dependent Task Offloading in Multi-UAV MEC Networks: A Graph Attention Enhanced DRL Approach*，DOI 10.1109/TMC.2025.3628608。此目录是充电场景适配，不是原作者官方代码或其UAV/DAG/JSPO完整复现。

## 保留的两项差异

原始节点仍为5维：`[workload, transport, in_degree, out_degree, status]`，对应原文四项属性及动态执行状态。MCS、FCS、EV各用独立5→64输入投影。

| 字段 | 定义 |
|---|---|
| workload | EV需求电量÷充电功率；MCS剩余任务充电分钟；FCS占用槽位剩余充电分钟之和；除以1000分钟 |
| transport | MCS–EV、FCS–EV、MCS–FCS跨类型物理边距离×单位行驶能耗，按节点求和，再除以单次最大EV充电量 |
| in/out degree | 当前无符号物理图的入/出度，不含自环，除以314；双向边使两项相等 |
| status | EV未安排−1、FCS服务0、MCS服务1、失败−2、无需充电−3；MCS空闲−1、服务0、补电1、失效−2；FCS全空−1、部分占用0、全满1 |

transfer是传输负担的充电场景代理，不等于实际单方行驶成本。图仍是物理服务/竞争关系，不是DAG；原始特征构建、归一化及拓扑不因本次Q输入修改而改变。

Reward仍是已匹配订单预测最晚完工时刻的负增量：`r=T_before−T_after`。匹配时冻结`F_i=当前分钟+赴约时间+剩余充电时间`；MCS赴约取双方行驶时间最大值，FCS只取EV赴站时间；`T=max(F_i)`。reset订单只初始化T，后续不重复计奖。未服务/失败订单不进入T，不加local outcome、等待、安全、经济或失败惩罚。此目标不能等价为最大化充电成功率。

全局makespan增量仍复制给每辆MCS最近一次真实决策；首次决策前的事件不回填未来动作。这属于与local outcome v1不同的reward及归属设计，不把复制的团队奖励当作可加的局部信用。

## 与GAT-D3QN对齐的部分

- 三类原始输入统一为64维后，GAT层和forward、无符号双向边/自环的实现直接继承`gat_d3qn.model.Encoder`；两层单头64维，纯TD端到端训练，无辅助loss。
- QNetwork.forward直接继承`gat_d3qn.model.QNetwork.forward`。Q输入为：当前MCS64＋TopK10×(候选EV64＋Stay/距离/能量裕量3)＋剩余时间1，共**735维**。补齐候选按mask整体置零。
- 不展开全部315个节点的表示，不额外输入全局业务统计。全图仍用于GAT消息传递；FCS及非候选节点可通过邻域聚合间接影响当前MCS/候选表示。
- 同一512→256→128→128主干及V/A头，`Q=V+A−mean(A)`；同一epsilon-greedy、合法动作掩码、采样和Double-DQN TD更新，均直接复用对应实现。
- 同一安全筛选、紧急度TopK、固定High、补电、匹配和仿真执行规则。
- **gamma由此前的0.9对齐为0.99**。Replay使用同一finish逻辑：同一MCS、同一Serve阶段相邻决策连接，实际延迟/间隔用gamma指数折扣；Serve或场景结束不bootstrap。闭合阶段记录与共享执行器一致。
- 相同训练超参数：1500轮、种子42–1541、每场景200步；每8轮64次TD更新，Adam0.001、batch128/micro4、回放50000/warmup1024、tau0.005、epsilon1→0.05/50000物理步、grad clip0.5。
- 相同验证4000–4015、每80轮及初始验证；best按最大成功率0.001容差内比较净收益，与gat_d3qn一致，不再按makespan回报选择。

原始输入层尺寸不同会改变参数量与随机数消耗；任务头的结构、初始化规则与forward完全相同，不承诺相同seed时初始权重逐位相同。

## 正式训练输出

按用户要求，当前实现直接作为GAT-D3QN-original，不另设带版本标记的实验目录。
正式训练从头运行1500轮，直接重置并使用 **`results/formal/`**，覆盖此前该目录的训练和测试产物。
模型标识为`gat_d3qn_original`。735维Q头无法使用此前全图Q头的训练状态续训。

此前代码归档仅用于历史追溯；正式训练和评测均以当前实现及results/formal为准。

从`/srv/AI_projects/zyongjay/PPO_v10`运行：

```bash
.venv/bin/python -m unittest experiments.baselines.gat_d3qn_original.test_original -v
.venv/bin/python -m experiments.baselines.gat_d3qn_original.train --device cuda
.venv/bin/python -m experiments.baselines.gat_d3qn_original.evaluate --device cuda
```

正式测试仍固定4100–4199完整100场景，每场景200步；默认仅latest，五项主指标、三项收益分量和MCS实际移动总成本口径不变。本次按用户要求从头开启1500轮正式训练，结果直接写入results/formal。
