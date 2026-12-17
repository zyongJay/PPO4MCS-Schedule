# 深度学习但不使用图模块：新一轮筛选

日期：2026-10-25。用户已否决XKSDN；本轮优先普通深度强化学习及非图编码器，保留2024起、优先2025–2026、CCF B以上、外部EV/MCS空间调度的要求。此前已否决的组内SA-MSRSO、预测驱动LPPO、VM调度SPANE不再作为优先候选。

## 场景最贴近的新候选：MARL-ES（待全文确认无图）

**Multiagent Deep Reinforcement Learning With Evolutionary Strategy for Mobile Charging Vehicles Dispatching**

- Hua Li, Bongju Jeong；Yonsei University。
- IEEE Transactions on Neural Networks and Learning Systems（TNNLS，CCF B）。正式刊期2026年7月，37(7):3146–3160。
- DOI：[10.1109/TNNLS.2025.3649341](https://doi.org/10.1109/TNNLS.2025.3649341)。DOI中的2025不是首次在线年份的充分证据，本轮不将其写成“在线2025”。
- [作者机构书目与摘要](https://yonsei.elsevierpure.com/en/publications/multiagent-deep-reinforcement-learning-with-evolutionary-strategy/)、[IEEE CIS当期目录](https://ieee-cis.blogspot.com/2026/07/?m=1)、[出版商记录](https://ieeexplore.ieee.org/document/11330168/)、[CCF B类条目](https://www.ccf.org.cn/Academic_Evaluation/AI/zgjsjxhtjgjxskw/bl/2017-04-25/591970.shtml)。

摘要明确：将移动充电车动态调度建模为MDP，采用CTDE多智能体深度RL与神经网络状态价值估计，在动作空间使用变异和分段交叉搜索。研究随机EV请求、移动成本及能源约束，评价利润、运营成本和移动距离。

本项目判断：它处理移动充电服务的动态供需与空间调度，且学习模型直接参与调度，比预测驱动部署或定价解释路线更贴近需求。若保留进化动作搜索，这是整套方法对照；若固定当前PPO与Actor，仅移植普通编码器，则已不再是完整MARL-ES。

**尚未满足最终入选核验：**公开摘要和元数据没有展示网络内部结构。本轮未取得全文或核实作者代码，无法严格排除隐藏的图编码器，不能因为标题/摘要没写GNN就断言“无图”。暂不编造MLP层数、激活函数、是否采用PPO或DDPG。全文还需检查：状态组织、价值网络、历史数据用途、调度动作、补电约束、全局/局部信息与运行时搜索预算。

## EV网络场景的补充：ReDirect（2025）

**Real-Time Distributed Charging Station Recommendation for Electric Vehicles: A Federated Meta-RL Approach**

- Yongchao Zhang, Jia Hu, Geyong Min, Jie Gao, Nektarios Georgalas。
- TMC 2025，24(7):5857–5870，CCF A。
- DOI：[10.1109/TMC.2025.3539496](https://doi.org/10.1109/TMC.2025.3539496)。
- 正式书目：[资助项目公开成果页](https://cordis.europa.eu/project/id/101008297/results)；[作者论文摘要](https://www.researchgate.net/publication/388777846_Real-Time_Distributed_Charging_Station_Recommendation_for_Electric_Vehicles_A_Federated_Meta-RL_Approach)。
- 方法线索：[作者学位论文第6章](https://ore.exeter.ac.uk/repository/bitstream/handle/10871/139073/PhD_Thesis_Yongchao_Zhang.pdf?sequence=1)。本轮通过公开检索索引核对了第6章方法段落，未成功下载整份PDF，也未取得期刊版全文。

对应章节描述了基于本地轨迹的自编码器策略表征、MAML式本地策略更新与联邦聚合，可作为“非图的其他智能体行为表征”线索。仍需核对期刊版网络结构，不能把学位论文局部段落等同于期刊版完整无图审计。

场景局限：决策为EV选择固定充电站，不是空闲MCS移动部署；联邦学习和元学习也不等于更强的空间编码。因此其优先级低于MARL-ES。

## 其他线索的处理

- 2PM-MARL（PAKDD 2024，10.1007/978-981-97-2262-4_23）直接研究MCS在线部署，但原版网络尚未核实。作者2025年的MAC-DP公开仓库是扩展工作，不能据其结构断言原版无图。
- MAC-DP（JDSA 2025，10.1007/s41060-025-00838-4）与场景贴近，但不能用它取代满足CCF B门槛的正式文献。
- Online Spatial-Temporal EV Charging Scheduling with Incentive Promotion（TIST 2024，10.1145/3678180）在[作者主页](https://lpyting.github.io/)被标为knowledge graph embedding，故不作为“明确不使用图模块”的优先候选。
- IJCAI 2025 HCSPO仍涉及预测与规划；未确认其编码器前不重新包装成无图方法。

## 当前结论

MARL-ES是本轮最值得优先取得全文的新线索，场景、年份、CCF评级和深度RL已核实；“网络中确无图模块”仍未核实。ReDirect补充了更接近EV网络、非图表征的方向，但场景与版本证据有限。本轮不把任何一篇摘要级候选标记为已完全满足无图条件。
