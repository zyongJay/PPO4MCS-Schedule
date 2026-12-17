# 根据反馈收紧的外部对比文献调研

> 后续用户已否决XKSDN；最新条件为深度学习但不用图模块。请以[新一轮报告](NON_GRAPH_DL_REPORT.md)为准，本文保留历史筛选过程。

更新：2026-10-25。后续选文以本文件为准；REPORT.md保留上一轮调研经过。

## 已确认的筛选调整

1. SA-MSRSO为用户确认的组内工作，排除。
2. LPPO以预测驱动部署为重点，与当前空间表示比较目标不契合，移出优先候选。
3. SPANE的虚拟机调度场景偏远，移出优先候选，后续优先IoT/IoV等网络场景。
4. 保留用户选择的UAV-GAT论文（10.1109/TMC.2025.3628608）为“类似IoT场景、图模块+RL”备选。
5. 新增目标是“相同或很近的EV/MCS/IoEV调度场景，使用不同方法”；年份2024起，优先2025–2026；CCF B以上继续为硬要求。

## 首选深入阅读：XKSDN（2026）

**An Explainable KAN–Shapley Framework for Many-to-Many Electric Vehicle Charging Dispatch in Intelligent Transportation Systems**

- 作者：Wen-Dong Jiang, Chih-Yung Chang, Tzu-Chia Huang, Yue-Shi Lee, Diptendu Sinha Roy。
- 期刊：IEEE Transactions on Intelligent Transportation Systems（TITS，CCF B）。
- 正式卷期：27(9):11709–11725，2026年9月。作者实验室书目与DBLP/图书馆记录交叉核验；在线精确日期尚未核实，不采用摘要平台笼统的January 2026。
- DOI：[10.1109/TITS.2026.3688187](https://doi.org/10.1109/TITS.2026.3688187)。
- 一手来源：[作者实验室书目](https://aiit.csie.tku.edu.tw/publications/)、[作者关联页面所列论文摘要](https://www.researchgate.net/publication/404605807_An_Explainable_KAN-Shapley_Framework_for_Many-to-Many_Electric_Vehicle_Charging_Dispatch_in_Intelligent_Transportation_Systems)。
- 元数据交叉核验：[DBLP](https://dblp1.uni-trier.de/rec/journals/tits/JiangCHLR26.html)、[TRID](https://trid.trb.org/View/2780677)。

**已确认的摘要层面信息：**直接面向EV请求与多辆移动充电车的派单；方法包括时空/电量聚类、KAN效用学习、约束掩码与改进匈牙利匹配，以及Shapley解释。摘要未把方案描述为图神经网络加RL。KAN内部连接上的函数不等于对EV/MCS环境拓扑的消息传递。

**针对本项目的判断：**它比预测、云端VM或固定站功率控制更贴近空间派单，可补充一条“显式配对效用学习与组合匹配”的方法路线。此判断属于适配分析，不是原论文已有结论。

必须进一步核实两项差异：

1. 当前Low策略在EV成为紧急请求前，对空闲MCS选择Stay或quasi预调度目标；XKSDN摘要描述的是针对充电请求的派单。两者触发时机和可见信息可能不同，不可只凭同为MCS场景便视为相同决策问题。
2. 当前紧急EV已有统一全局匹配器；直接换成论文的匹配层会同时改变分配规则。若保持现有匹配器、仅借鉴KAN评价合法预调度候选，应命名为XKSDN-inspired，而非完整复现。

**证据边界：尚未取得全文或核实公开代码。** KAN监督标签/训练目标、是否存在其他学习环节、效用与匹配的耦合、停留/空驶/补电处理均待正文确认。因此目前将它定为最值得优先读全文的候选，尚不承诺实现完整算法，也不凭摘要断言其全部训练过程绝无RL。

## 2024年补充线索：2PM-MARL

**Multi-agent Reinforcement Learning for Online Placement of Mobile EV Charging Stations**，Lo Pang-Yun Ting, Chi-Chun Lin, Shih-Hsun Lin, Yu-Lin Chu, Kun-Ta Chuang。PAKDD 2024，pp.284–296，在线2024-04-25。DOI：[10.1007/978-981-97-2262-4_23](https://doi.org/10.1007/978-981-97-2262-4_23)。

[出版商记录](https://link.springer.com/chapter/10.1007/978-981-97-2262-4_23)和[作者机构记录](https://researchoutput.ncku.edu.tw/zh/publications/multi-agent-reinforcement-learning-foronline-placement-ofmobile-e/)确认其MCS在线部署与多智能体RL；PAKDD为CCF B，属于原IEEE检索范围之外的扩展线索，非当前首选。原文具体编码器未核实，不先归类为纯MLP或无图方法。

作者公开的[MAC-DP代码](https://github.com/LPYTing/MAC-DP)明确是这项2024工作的后续扩展，不能当作原版2PM-MARL的逐项复现；也不能因为后续版本在2025出现便把原论文改记为2025。

## 已筛过但不作为首选的工作

| 工作 | 处理原因 |
|---|---|
| TITS 2024：Coordinated Planning of EV Charging Stations and Mobile Energy Storage Vehicles in Highways With Traffic Flow Modeling；10.1109/TITS.2024.3472755 | EV与移动储能车直接相关，但主要是固定站选址、容量及运营规划的双层问题；对当前逐决策预调度不如XKSDN贴近。摘要级，不推断具体求解器 |
| TMC 2025：Towards Bi-Level Supply/Demand Balanced Charging Systems via Online Power Scheduling；10.1109/TMC.2025.3558550 | 在线正则化优化路线不同，但控制的是城市充电系统功率，不是移动充电车空间调度 |
| TMC 2026：Mobile Charging Stations in IoV: Joint Optimization of Order Service and Energy Replenishment；10.1109/TMC.2026.3709175 | 作者列表含Linfeng Liu，与用户已排除工作的作者重叠；仅有发现级元数据，本轮不当作已核实的外组候选，也未推定确属用户组内 |
| TSC 2024：A Bayesian Game Based Bidding Scheme for Mobile Charging Services in IoEV；10.1109/TSC.2023.3339452 | 作者含Linfeng Liu、Jia Xu，暂避开可能的组内重叠；且原问题含竞价 |
| TIA 2025：Menu-Based Pricing ... A Stackelberg Game；10.1109/TIA.2024.3522902 | 直接移动充电但侧重定价；未满足CCF A/B目录要求，不列正式候选 |
| Applied Energy 2026：Game-based scheduling of mobile charging robots for electric vehicle charging: A relay-like scheme；10.1016/j.apenergy.2025.126956 | 多机器人协作博弈与任务分配相关，但不满足当前CCF A/B期刊要求，不用SCI分区替代CCF等级 |
| IJCAI 2025：Reinforcement Learning for Hybrid Charging Stations Planning and Operation Considering Fixed and Mobile Chargers；10.24963/ijcai.2025/1113 | 涉及预测、固定站规划与移动调度共同优化；不能未经编码器核实就当作不同方法的纯RL基线 |

## 建议的候选组合

保留UAV-GAT作为类似IoT场景的图+RL候选；新增加XKSDN作为同为EV移动充电场景、KAN效用与匹配路线的候选。优先读XKSDN正文，确认其决策触发、训练目标与现有全局匹配器的关系后，再决定完整方法比较或模块适配。此轮未改训练代码或实验规则。
