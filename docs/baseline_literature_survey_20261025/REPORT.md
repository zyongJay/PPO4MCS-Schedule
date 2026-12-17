# 对比实验文献调研：2024年起，优先2025–2026年

> 最新条件及结果见[深度学习无图方向报告](NON_GRAPH_DL_REPORT.md)：XKSDN已被用户否决；新增MARL-ES等线索并明确无图核验的证据边界。此前[定向修订报告](FOCUSED_REPORT.md)与下文保留历史筛选过程。

检索日期：2026-10-25。此版按用户确认的时间范围修订，保留2026-10-24版以便追溯。仅调整调研材料，未修改模型与训练任务。

## 筛选口径

- 期刊正式卷期或主会发表年份不得早于2024，优先2025–2026；另列首次在线年份，避免把早期工作误写为新工作。
- CCF B及以上：TMC、TON、TSC、INFOCOM、MobiCom为A，TITS为B。会议仅考虑主会Full/Regular论文。MobiCom是ACM会议，按用户提供的范围保留。
- [CCF网络目录](https://www.ccf.org.cn/Academic_Evaluation/CN/)、[TSC的A类条目](https://www.ccf.org.cn/Academic_Evaluation/TCSE_SS_PDL/zgjsjxhtjgjxskw/al/2023-03-09/787259.shtml)、[TITS的B类条目](https://www.ccf.org.cn/c/2017-04-25/592170.shtml)。部分官网页面有405或JS验证，检索索引仍可核验分类。
- “有图问题”不等于使用图神经网络；全文不可得的论文不作超参数与实现细节推断。下述适配意见是针对本项目的分析，不是原论文已经验证的结论。

## 2025–2026年主要候选

| 方向 | 方法与文献 | 正式发表 / 首次在线 | CCF | 当前证据 | 本项目用途 |
|---|---|---|---|---|---|
| 直接MCS–EV | SA-MSRSO：Multi-Scenario Robust Stochastic Optimization Based Approach for Scheduling of Mobile Charging Stations | TMC 2026, 25(1):67–83 / 2025 | A | 作者书目、论文摘要；未获全文 | 非RL的需求不确定性与主动调度对照 |
| 直接MCS–EV | LPPO：Reinforcement Learning-Based Adaptive Mobile Charging Station Placements in Mobile-Fixed Charging Stations Collaboration Network | TITS 2026, 27(3):3773–3787 / 2025 | B | 作者书目、论文摘要；未获全文 | 固定/移动充电协同，预测加PPO对照 |
| 相似资源调度 | SPANE：Symmetry-Preserving Architecture for Multi-NUMA Environments (SPANE): A Deep Reinforcement Learning Approach for Dynamic VM Scheduling | INFOCOM 2025主会 / 2025 | A | IEEE元数据、作者全文、公开代码 | 不用图的集合表示与资源竞争调度 |
| 图资源调度 | ECMWS：Electricity Cost Minimization for Multi-Workflow Allocation in Geo-Distributed Data Centers | TSC 2025, 18(3):1397–1411 / 2025 | A | 作者全文、作者书目、公开代码入口 | 普通GCN表示对照，优先考虑 |
| 图资源调度 | Demeter：Exploiting Wide-Area Resource Elasticity With Fine-Grained Orchestration for Serverless Analytics | TON 2025, 33(1):398–413 / 2024 | A | 作者全文、IEEE元数据 | 异构时序图表示对照 |
| 图资源调度 | Adaptive GAT + D3QN：Joint UAV Placement and Dependent Task Offloading in Multi-UAV MEC Networks: A Graph Attention Enhanced DRL Approach | TMC 2026, 25(4):5285–5301 / 2025 | A | IEEE摘要、目录、卷期；未获全文 | 近期GAT表示对照，待全文确认变体 |

### 1. SA-MSRSO：直接相关的近期非RL候选

Linfeng Liu, Youheng Zheng, Yu Tang, Jia Xu。DOI：[10.1109/TMC.2025.3590688](https://doi.org/10.1109/TMC.2025.3590688)。

论文摘要描述：根据历史充电需求估计多种未来场景的分布，以鲁棒随机优化安排空闲MCS主动移动，并使用多元回归树求解。目标涉及调度成本、充电收益及成功充电比例。[论文摘要](https://www.researchgate.net/publication/393776543_Multi-Scenario_Robust_Stochastic_Optimization_based_Approach_for_Scheduling_of_Mobile_Charging_Stations)、[作者主页](https://xujia-njupt.github.io/xujia.github.io/)。

适配判断：场景和目标直接相关，适合与RL方法比较。历史需求分布只能由训练数据估计；改为在当前合法TopK中决策后，应注明动作空间适配。目前缺全文，尚不能承诺复现其完整优化模型。

### 2. LPPO：与当前MCS/FCS协同背景贴近

Peisong Li, Sihao Chen, Bing Li, Minzhen Wang, Changle Li, M. Shamim Hossain。DOI：[10.1109/TITS.2025.3607869](https://doi.org/10.1109/TITS.2025.3607869)。

摘要提出MFCSCN协同网络，以LightGBM预测FCS负载，结合PPO调整MCS部署。[论文摘要](https://www.researchgate.net/publication/395979495_Reinforcement_Learning-Based_Adaptive_Mobile_Charging_Station_Placements_in_Mobile-Fixed_Charging_Stations_Collaboration_Network)、[作者书目](https://person.zufe.edu.cn/LiBing/zh_CN/index.htm)。

适配判断：可作为“显式需求预测+调度策略”的整套方法对照。它引入历史数据和预测器，不能仅凭使用PPO便归入严格的输入表示对照。作者主页混写2025与27(3)，本版按正式卷期记2026；摘要平台的“January 2025”不作为精确在线日期。

### 3. SPANE：无图集合表示的新候选

Tin Ping Chan, Yunlong Cheng, Yizhan Zhu, Xiaofeng Gao, Guihai Chen。DOI：[10.1109/INFOCOM55648.2025.11044446](https://doi.org/10.1109/INFOCOM55648.2025.11044446)。

原文使用共享资源编码与均值池化，保证资源重排时价值不变、动作输出相应重排；实验是包含dueling、double及n-step技术的DQN。[作者全文](https://arxiv.org/pdf/2504.14946)、[IEEE主会记录](https://ieeexplore.ieee.org/abstract/document/11044446)、[作者代码](https://github.com/ChanTinPing/SPANE)。

适配判断：可借鉴为Set-PPO，与Nodeonly区分局部自身表示和集合上下文表示；保留本项目统一PPO及任务头时，应称SPANE-inspired。它不属于GAT或Transformer，也不是原文PPO。候选重排测试需让特征、掩码和关系项同步重排。

### 4. ECMWS：普通GCN+PPO，优先落实的图对照

Shuang Wang, He Zhang, Tianxing Wu, Yueyou Zhang, Wei Emma Zhang, Quan Z. Sheng。DOI：[10.1109/TSC.2025.3562325](https://doi.org/10.1109/TSC.2025.3562325)。

原文分别编码工作流图和资源图，使用GCN与图自编码器，并通过RAPPO进行资源分配；完整框架还含排序、期限划分和资源分配规则。[作者全文](https://arxiv.org/pdf/2504.20105)、[作者公布的代码入口](https://gitee.com/public-artifacts/ecmws-experiments)、[作者书目](https://tianxing-wu.github.io/files/cv.pdf)。

适配判断：借鉴普通GCN聚合，与XORSGCN比较无符号邻域混合和正负关系传播。当前EV不存在工作流DAG，不构造虚假任务依赖；继续沿用当前PPO、reward和动作规则，命名GCN-PPO（ECMWS-inspired）。原文图自编码预训练如保留，必须单列训练预算；遵循本项目无辅助项约束时，不引入额外重构损失。预印本模板页眉“November 2024”不是正式发表日期，正式卷期为2025。

### 5. Demeter：异构时序图，而非普通GAT

Xiaofei Yue, Song Yang, Liehuang Zhu, Stojan Trajanovski, Fan Li, Xiaoming Fu。DOI：[10.1109/TNET.2024.3486788](https://doi.org/10.1109/TNET.2024.3486788)。

方法结合任务DAG编码、异构时序图HTGNN和MAPPO，实现跨数据中心细粒度编排。[作者全文](https://tstojan.github.io/pub/IEEEToN_2025Demeter_ServerlessOrchestration.pdf)、[IEEE记录](https://ieeexplore.ieee.org/document/10742121/)。

适配判断：适合检验异构类型/时间上下文能否替代显式符号传播。若仅采用其空间部分，应注明模块裁剪；若增加历史窗口，其他表示方法也需获得等量历史，否则同时改变了可见信息。正式卷期2025，但首次在线2024，时间优先级低于真正2025起在线的工作。

### 6. Adaptive GAT + D3QN：近期注意力图候选

Cheng Zhan, Wei Liu, Kaifeng Song, Rongfei Fan, Jun Liu, Han Hu。DOI：[10.1109/TMC.2025.3628608](https://doi.org/10.1109/TMC.2025.3628608)。

论文用GAT编码依赖任务DAG，任务卸载采用D3QN，另与UAV部署/关联优化交替执行。[IEEE摘要与发表信息](https://ieeexplore.ieee.org/abstract/document/11224636/authors)。首次在线为2025-11-03，正式刊期2026年4月。

适配判断：作为GAT-PPO的近期文献依据；取得全文后再确定注意力、边信息和归一化实现。只替换GAT表示属于模块适配；保留D3QN则是算法整体对照。目前不把未知细节补成自定义实现并声称复现。

## 其余候选与旧清单调整

| 方法 | 年份 / 期刊会议 | 本版处理 |
|---|---|---|
| SpaceSched | MobiCom 2025，A | 保留为相似资源调度背景；空间覆盖和队列协调相关，当前没有证据将其归为GNN/PPO；首批实现优先级低 |
| SA-MADRL / SA-MADRL-M | TMC 2024，A；在线2024 | 保留为2024补充；作者全文可得，MCS-only变体可参考，但原方法未纳入FCS |
| OCS | TSC 2024，A；在线2024 | 保留为2024补充；自注意力/Transformer+PPO，可供Attention-PPO借鉴 |
| HRL-ACRA | TSC 2024，A；在线2023 | 放入早期在线背景；边特征感知GAT+层级PPO有代码，不计作2025–2026新方法 |
| PS-IMCS | TITS 2024，B；在线2023 | 放入早期在线背景；吸引/排斥需求力可支撑关系建模动机 |
| PMASIM | TMC 2024，A；在线2023 | 放入早期在线背景；热力图分配可供机制参考 |
| TapFinger | INFOCOM 2023，A | 移出本版时间范围内的候选，只作历史背景 |
| CARE / MFHRL | TMC 2022，A | 移出本版时间范围内的候选，只作历史背景 |

SpaceSched：[官方主会列表](https://www.sigmobile.org/mobicom/2025/accepted.html)、[作者机构摘要](https://scholars.cityu.edu.hk/en/publications/spacesched-a-constellation-wide-scheduling-system-for-resolving-g/)。其余保留文献的全文、DOI与代码入口见papers.csv和2026-10-24版。

## 针对当前实验的选择建议

建议先落实普通GCN-PPO，再落实GAT-PPO；增加一种无图集合表示Set-PPO，可减少“仅因汇总邻域/候选信息而获益”的解释空间。Demeter作为后续异构/时序表示对照。此顺序是按本项目适配成本和归因价值给出的判断，不是论文间已有性能排名。

直接同场景方法方面，优先研读SA-MSRSO与LPPO全文后择一实现；如短期无法取得全文，可先采用有作者全文的2024年SA-MADRL-M作为补充，不用自行补全未知细节。

表示比较继续统一可见节点信息、原始特征屏蔽方案、合法筛选、Stay+TopK、匹配器、补电策略、Actor/Critic打分形式、PPO及local_outcome_reward v1。沿用本项目允许的32维普通表示与双32维符号拼接接口，同时报告参数量与推理开销。新增适配基线不加辅助loss；主模型几何辅助λ=0.01带来的差异需披露，纯表示归因可使用既有PPO-only对照。

最终统一在4100–4199固定场景评估五类业务指标及既定收益、MCS cost拆解。论文原场景中的提升比例不能作为本项目适配结果，也不能由文献预先断言符号图更优。真正支持符号图合理性的证据，应来自相同条件下的无符号图、关系图与符号图比较。

## 附件

- papers.csv：已按定向反馈更新为15篇记录；当前保留UAV-GAT及待全文的XKSDN，包含移出原因、正式年份、在线年份、证据等级和适配判断。
- references.bib：上一轮时间范围内12篇正式文献，不含2022/2023年移出项；本轮XKSDN另见focused_references.bib。
- sources.json：来源链接、范围与全文可得性记录。没有把所有论文全文下载到本地；“已核实全文”指在线作者PDF中相关方法段落已核对。
