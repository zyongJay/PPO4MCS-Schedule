# 用于MCS–EV对比实验的文献调研

调研日期：2026-10-24（Asia/Shanghai）。本轮筛出10篇正式候选、1篇直接相关候补，覆盖TMC、TON、TSC、TITS、INFOCOM和MobiCom。以下“优先级、适配方式、成本”为面向本项目的分析，不是原论文作者的实验结论。尚未实现或复现实验，也未改变正在运行的Handcrafted训练。

## 筛选口径与来源

发表场所按CCF推荐国际学术会议和期刊目录A/B分类筛选，不把JCR分区、影响因子或其他T1/T2分级换算为CCF等级。CCF于2026-03-31发布第七版目录；分类页面用于交叉核对，本次涉及场所均满足B及以上。会议只选择主会长文，排除Workshop、Demo、Poster、WiP等。MobiCom属于ACM，按用户指定范围纳入。

| 场所 | CCF等级 | 类型 |
|---|---|---|
| TMC | A | 期刊 |
| TON | A | 期刊 |
| TSC | A | 期刊 |
| TITS | B | 期刊 |
| INFOCOM | A | 会议，限主会长文 |
| MobiCom | A | 会议，限主会长文 |

来源：[CCF第七版目录发布说明（2026-03-31，4月9日勘误）](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml)；[CCF计算机网络分类](https://www.ccf.org.cn/Academic_Evaluation/CN/)；[CCF软件工程/系统软件/程序设计语言分类](https://www.ccf.org.cn/Academic_Evaluation/TCSE_SS_PDL/)；[CCF交叉/综合/新兴分类](https://www.ccf.org.cn/Academic_Evaluation/Cross_Compre_Emerging/)；[MobiCom2025主会录用名单](https://www.sigmobile.org/mobicom/2025/accepted.html)。

IEEE Xplore部分页面存在JavaScript验证，本轮优先用IEEE可检索元数据、作者公开论文、作者机构页面和作者代码仓库核对。证据深度逐篇标明；未取得全文的论文不声称完成全部实现细节审读。作者版的大文件无法完整打开时，用索引/摘要筛选，不推断其未核实的优化器或图层超参数。

## 直接相关：MCS为EV提供移动充电服务

### A1．SA-MADRL / SA-MADRL-M — TMC 2024，CCF A

**Multi-Agent Deep Reinforcement Learning Based Scheduling Approach for Mobile Charging in Internet of Electric Vehicles**

Linfeng Liu, Zhuo Huang, Jia Xu. IEEE Transactions on Mobile Computing, 23(10), 2024, 10130–10145. DOI：[10.1109/TMC.2024.3373410](https://doi.org/10.1109/TMC.2024.3373410)。

- 原方法：局部观测与平均场相互作用的Q网络、目标Q网络和同类型参数共享。
- 能支持的比较：检验传统局部/平均场多智能体策略与图学习表示的差别。
- 本项目适配判断：优先采用论文已有的MCS-only变体；邻居动作意图需对齐，当前FCS与TopK规则属于适配改动。
- 实现优先级：整套方法对照优先；预计改动成本：中高。
- 核对边界：论文SA-MADRL-M保持EV沿路线行驶；完整SA-MADRL同时调度MCS与EV。结论明确原调度未纳入FCS，不能当作当前MCS/FCS协同环境的无改动复现。
- 证据：作者版全文；IEEE元数据。[主要来源](https://xujia-njupt.github.io/xujia.github.io/Paper/2024TMC2.pdf)；作者公开代码本轮未核实。

### A2．PS-IMCS — TITS 2024，CCF B

**A Placement Strategy for Idle Mobile Charging Stations in IoEV: From the View of Charging Demand Force**

Linfeng Liu, Su Liu, Jiagao Wu, Jia Xu. IEEE Transactions on Intelligent Transportation Systems, 25(5), 2024, 3870–3884. DOI：[10.1109/TITS.2023.3329453](https://doi.org/10.1109/TITS.2023.3329453)。

- 原方法：EV需求吸引力、空闲MCS排斥力、梯度力候选动作与MDP价值决策。
- 能支持的比较：直接支撑服务关系与资源竞争应区分处理的场景动机。
- 本项目适配判断：可将力场指标适配为当前合法候选的评价；若只保留力场排序，命名Force-TopK或PS-IMCS-inspired，不称完整复现。
- 实现优先级：动机与非神经基线优先；预计改动成本：中。
- 核对边界：论文自身不使用符号GNN。吸引/排斥的物理类比支持建模动机，但不证明XORSGCN性能更好。
- 证据：作者版全文；作者版DOI。[主要来源](https://xujia-njupt.github.io/xujia.github.io/Paper/2023TITS.pdf)；作者公开代码本轮未核实。

### A3．PMASIM — TMC 2024，CCF A

**Providing Active Charging Services: An Assignment Strategy With Profit-Maximizing Heat Maps for Idle Mobile Charging Stations**

Linfeng Liu, Houqian Zhang, Jia Xu, Ping Wang. IEEE Transactions on Mobile Computing, 23(3), 2024, 2139–2152. DOI：[10.1109/TMC.2023.3247441](https://doi.org/10.1109/TMC.2023.3247441)。

- 原方法：潜在需求收益热力图与空闲MCS收益导向分配。
- 能支持的比较：比较显式潜在需求建模与学习型空间表示。
- 本项目适配判断：需要重建热力图概率及位置选择；限制到Stay/TopK并保留现有匹配器时属于改写版。
- 实现优先级：相关工作与方法对照；预计改动成本：中高。
- 核对边界：原场景限制部分EV私有信息；不可使用真实未来轨迹生成热力图，也不能直接套用论文收益数值。
- 证据：作者版索引与作者上传的论文摘要；卷期元数据交叉核对。[主要来源](https://xujia-njupt.github.io/xujia.github.io/Paper/2023TMC1.pdf)；作者公开代码本轮未核实。

## 相似资源调度：服务资源移动、接纳与空间竞争

### B1．CARE / MFHRL — TMC 2022，CCF A

**Joint Charging and Relocation Recommendation for E-Taxi Drivers via Multi-Agent Mean Field Hierarchical Reinforcement Learning**

Enshu Wang, Rong Ding, Zhaoxing Yang, Haiming Jin, Chenglin Miao, Lu Su, Fan Zhang, Chunming Qiao, Xinbing Wang. IEEE Transactions on Mobile Computing, 21(4), 2022, 1274–1290. DOI：[10.1109/TMC.2020.3022173](https://doi.org/10.1109/TMC.2020.3022173)。

- 原方法：Manager/Worker层级强化学习及两层平均场近似。
- 能支持的比较：比较平均场资源竞争建模与图关系建模。
- 本项目适配判断：出租车映射为移动服务资源；若保持固定High，只能借鉴低层/平均场机制，不能声称复现完整MFHRL。
- 实现优先级：备选整套方法对照；预计改动成本：高。
- 核对边界：充电是出租车自身补能，乘客订单才是服务需求；不能混称直接MCS-EV服务论文。
- 证据：作者机构全文；作者机构元数据。[主要来源](https://engineering.purdue.edu/~lusu/papers/TMC2022.pdf)；作者公开代码本轮未核实。

### B2．OCS — TSC 2024，CCF A

**Latency-Aware Container Scheduling in Edge Cluster Upgrades: A Deep Reinforcement Learning Approach**

Hanshuai Cui, Zhiqing Tang, Jiong Lou, Weijia Jia, Wei Zhao. IEEE Transactions on Services Computing, 17(5), 2024, 2530–2543. DOI：[10.1109/TSC.2024.3394689](https://doi.org/10.1109/TSC.2024.3394689)。

- 原方法：自注意力/Transformer空间特征提取、合法节点过滤、PPO。
- 能支持的比较：区分图结构先验优势与一般注意力表示能力。
- 本项目适配判断：借鉴自注意力编码替换图编码，保留当前Actor/Critic/PPO和可见信息；命名Transformer-PPO（OCS-inspired）。
- 实现优先级：表示对照优先；预计改动成本：中。
- 核对边界：不是DQN方法；原文训练采用PPO与GAE。
- 证据：作者版全文及正式卷期版；PPO/Transformer机制核实。[主要来源](https://www.zhiqingtang.com/wp-content/uploads/2025/02/TSC2024Cui.pdf)；作者公开代码本轮未核实。

### B3．SpaceSched — MobiCom 2025，CCF A

**SpaceSched: A Constellation-Wide Scheduling System for Resolving Ground Track Congestion in Remote Sensing**

Zehua Sun, Tao Ni, Pengfei Hu, Tao Gu, Weitao Xu. Proceedings of the 31st Annual International Conference on Mobile Computing and Networking, 2025, 832–847. DOI：[10.1145/3680207.3765249](https://doi.org/10.1145/3680207.3765249)。

- 原方法：覆盖分配、卫星选择与队列调节的层级调度系统。
- 能支持的比较：资源空间聚集与重复覆盖的旁证。
- 本项目适配判断：可借鉴避免重复覆盖、资源冗余与队列拥塞的设计；轨道/姿态动作不适宜直接映射当前TopK。
- 实现优先级：相关工作备选，非首批实现；预计改动成本：高。
- 核对边界：MobiCom为ACM会议；本篇是主会长文，非Workshop/Demo。当前不将其认定为GNN或PPO论文。
- 证据：主会官方录用名单、作者机构摘要与作者版索引；16页主会论文。[主要来源](https://scholars.cityu.edu.hk/en/publications/spacesched-a-constellation-wide-scheduling-system-for-resolving-g/)；作者公开代码本轮未核实。

## 不同图模块：无显式符号平衡传播的资源调度表示

### C1．TapFinger — INFOCOM 2023，CCF A

**TapFinger: Task Placement and Fine-Grained Resource Allocation for Edge Machine Learning**

Yihong Li, Tianyu Zeng, Xiaoxi Zhang, Jingpu Duan, Chuan Wu. IEEE INFOCOM 2023 - IEEE Conference on Computer Communications, 2023. DOI：[10.1109/INFOCOM53939.2023.10229031](https://doi.org/10.1109/INFOCOM53939.2023.10229031)。

- 原方法：异构图注意力HAN、任务选择/资源分配动作分解、冲突协调与MAPPO。
- 能支持的比较：检验异构关系注意力是否足以替代显式符号传播。
- 本项目适配判断：优先借鉴HAN表示，映射MCS/FCS/EV类型及服务/竞争关系；不引入额外全局shortcut信息；命名HAN-PPO（TapFinger-inspired）。
- 实现优先级：图表示对照最高；预计改动成本：中高。
- 核对边界：只使用HAN不是完整TapFinger；完整方法还含任务选择、资源分配和冲突训练处理。作者README提示旧配置与当前代码可能不兼容。
- 证据：主会作者版全文、IEEE元数据、作者代码仓库。[主要来源](https://0xxz.github.io/yhli-infocom23.pdf)；[作者代码](https://github.com/nooblyh/TapFinger)。

### C2．HRL-ACRA — TSC 2024，CCF A

**Joint Admission Control and Resource Allocation of Virtual Network Embedding via Hierarchical Deep Reinforcement Learning**

Tianfu Wang, Li Shen, Qilin Fan, Tong Xu, Tongliang Liu, Hui Xiong. IEEE Transactions on Services Computing, 17(3), 2024, 1001–1015. DOI：[10.1109/TSC.2023.3326539](https://doi.org/10.1109/TSC.2023.3326539)。

- 原方法：边特征感知深层GAT、初始残差与恒等映射、GRU/seq2seq、层级PPO。
- 能支持的比较：排除模型仅因使用边信息或深层邻域建模而占优。
- 本项目适配判断：优先提取边特征感知GAT；使用当前节点/边可观测信息和统一PPO，保留节点角色而不使用符号平衡传播。
- 实现优先级：图表示对照最高；预计改动成本：中高。
- 核对边界：完整框架含接纳控制与下层内在奖励；固定High且沿用当前reward时只能称模块适配。正式卷期为2024，早期在线为2023。
- 证据：作者预印本全文、IEEE元数据与作者代码仓库。[主要来源](https://arxiv.org/pdf/2406.17334)；[作者代码](https://github.com/GeminiLight/hrl-acra)。

### C3．Demeter — TON 2025，CCF A

**Exploiting Wide-Area Resource Elasticity With Fine-Grained Orchestration for Serverless Analytics**

Xiaofei Yue, Song Yang, Liehuang Zhu, Stojan Trajanovski, Fan Li, Xiaoming Fu. IEEE Transactions on Networking, 33(1), 2025, 398–413. DOI：[10.1109/TNET.2024.3486788](https://doi.org/10.1109/TNET.2024.3486788)。

- 原方法：DAGNN依赖编码、异构时序图HTGNN、MAPPO与动作剪枝。
- 能支持的比较：比较显式符号关系与时序/异构结构表示。
- 本项目适配判断：主要考虑其HTGNN空间/时间表示；当前没有自然任务DAG，不为复现而虚构DAG；时间窗口输入需同步控制。
- 实现优先级：第二批图表示备选；预计改动成本：高。
- 核对边界：完整方法同时建模任务DAG与函数-数据中心部署图，不等于单个普通GAT；正式卷期为2025，在线为2024。
- 证据：作者版全文；IEEE正式卷期元数据；作者主页交叉核对。[主要来源](https://tstojan.github.io/pub/IEEEToN_2025Demeter_ServerlessOrchestration.pdf)；作者公开代码本轮未核实。

### C4．Adaptive GAT + D3QN / JSPO — TMC 2026，CCF A

**Joint UAV Placement and Dependent Task Offloading in Multi-UAV MEC Networks: A Graph Attention Enhanced DRL Approach**

Cheng Zhan, Wei Liu, Kaifeng Song, Rongfei Fan, Jun Liu, Han Hu. IEEE Transactions on Mobile Computing, 25(4), 2026, 5285–5301. DOI：[10.1109/TMC.2025.3628608](https://doi.org/10.1109/TMC.2025.3628608)。

- 原方法：任务DAG的自适应GAT+D3QN，以及UAV部署/关联的JSPO交替优化。
- 能支持的比较：比较无符号注意力与显式符号通道。
- 本项目适配判断：仅适配GAT表示时继续用当前PPO；保留D3QN则属于整套算法对照。不能给MCS-EV凭空加入任务依赖。
- 实现优先级：新近补充文献；预计改动成本：中高。
- 核对边界：摘要与目录足以确认GAT及D3QN，但超参数和具体GAT变体仍待全文；正式卷期2026，在线2025。
- 证据：IEEE摘要、卷期和目录（Section V: Adaptive GAT for Task Offloading With D3QN）；未获全文。[主要来源](https://xplorestaging.ieee.org/document/11224636)；作者公开代码本轮未核实。

## 直接相关候补：书目已确认、全文待获取

### A4．LPPO / MFCSCN — TITS 2026，CCF B

**Reinforcement Learning-Based Adaptive Mobile Charging Station Placements in Mobile-Fixed Charging Stations Collaboration Network**

Peisong Li, Sihao Chen, Bing Li, Minzhen Wang, Changle Li, M. Shamim Hossain. IEEE Transactions on Intelligent Transportation Systems, 27(3), 2026, 3773–3787. DOI：[10.1109/TITS.2025.3607869](https://doi.org/10.1109/TITS.2025.3607869)。

- 原方法：摘要所述LightGBM负载预测与PPO移动站部署；完整结构待全文核实。
- 能支持的比较：直接的固定/移动充电协同预测驱动部署对照。
- 本项目适配判断：需额外历史负载训练数据；预测器只能使用训练场景历史，不能使用测试未来需求。
- 实现优先级：直接相关候补，先获取全文；预计改动成本：中高。
- 核对边界：作者主页有在线年份与正式卷期年份混写；按27(3)正式卷期记2026、DOI/在线年份2025。算法细节目前不作确定性复现承诺。
- 证据：作者主页核实书目信息；论文摘要可检索；未获全文，暂不定为首批复现。[主要来源](https://person.zufe.edu.cn/LiBing/zh_CN/index.htm)；作者公开代码本轮未核实。

## 针对本项目的实现次序

本项目已经明确以“不同输入表示”为主要比较对象。建议先做同一仿真、同一reward、同一任务头及PPO下的模块适配，再单列整套方法对比。下面是建议，尚未执行。

| 次序 | 建议模型名 | 文献依据 | 要回答的问题 |
|---|---|---|---|
| 1 | HAN-PPO（TapFinger-inspired） | C1，INFOCOM2023，有代码 | 异构类型和注意力是否已足够，显式符号通道是否仍有增益？ |
| 2 | EdgeGAT-PPO（HRL-ACRA-inspired） | C2，TSC2024，有代码 | 边特征感知和多跳残差聚合能否替代符号传播？ |
| 3 | Transformer-PPO（OCS-inspired） | B2，TSC2024，使用PPO | 一般自注意力能否达到图结构表示的效果？ |
| 4 | Force-TopK / PS-IMCS-adapted | A2，TITS2024 | 人工吸引/排斥建模是否足以指导当前调度？ |
| 5 | SA-MADRL-M-adapted | A1，TMC2024 | 同一业务场景中，平均场Q学习与当前方法的整套效果差异？ |

第1–3项最贴近当前研究目标。第4项作为有文献依据的非神经策略，比重复增加多种简单Greedy更有区分度。第5项保留原Q学习机制时会改变优化器，属于方法对比，不能与第1–3项合并解释为单一输入表示变量。若仅借鉴平均场表示并换成PPO，则命名MeanField-PPO，不再声称完整复现SA-MADRL。

TapFinger和HRL-ACRA的公开仓库已核实可访问；这不等同于已经验证能在本环境直接运行。其原任务选择/资源分配、接纳控制、内在奖励等流程不会自动迁入当前实验。SpaceSched虽满足场所等级要求，但与当前动作结构距离较大，建议用作资源空间冗余的相关工作，不为覆盖MobiCom而强行实施。

## 如何检验符号图在本场景的合理性

A2将EV需求和MCS竞争分别写成吸引、排斥影响，这给当前服务/竞争分开建模提供了直接场景动机。但力场类比本身不是符号图胜出的实验证据。C1、C2是有意义的强对手：无显式正负平衡传播的异构/边感知模型也可以利用类型和特征学习竞争，不能将它们描述为“无法建模竞争”。

建议保留以下可核对的比较关系：

1. Nodeonly与Handcrafted：分别代表独立自身属性表示和人工邻域摘要。
2. Unsigned-GCN/GAT：保持相同可见节点、原始特征和物理邻接，用邻接并集而不执行符号通道传播；处理清楚类型与边属性是否仍保留。
3. HAN/EdgeGAT：保留实体/关系类型及边信息，但不使用XORSGCN的符号平衡路径更新。这比仅与同构无符号GCN比较更能排除“收益来自异构结构或边信息”的替代解释。
4. XORSGCN：保留两路符号表示。所有方法使用相同Actor打分公式、Stay处理、Critic形式、PPO预算及reward，允许入口宽度按模型表示调整，报告参数量。

不能因为某无符号模型表现较差就断言“符号图普遍更优”。本场景可检验的机制是：服务吸引与供给竞争同时存在时，显式区分这两类传播是否减少资源聚集和重复预调度，并最终改善成功率、净收益与等待。可在相同100场景结果中进一步分析高竞争区域，辅助指标不替代用户既定业务指标。

XORSGCN主模型保留lambda=0.01几何辅助项，而模块对照使用纯PPO时，结论涵盖表示与几何训练机制的整体差异。若要更严格归因表示，应结合已有XORSGCN PPO-only模型/对照条件；两类结果单独说明，不修改当前正在运行的实验。

## 迁移时统一的实验条件

- 全部复用当前物理World、全局IEV匹配、固定High补电、阶段生命周期、能量安全筛选、Stay+9个quasi候选与相同掩码；不额外让论文原方法控制EV路线。
- 对于输入表示对照，保持当前原始特征版本与四项统计屏蔽约定一致；Handcrafted保留已批准的人工聚合，不能宣称它与自身属性模型拥有相同信息压缩。
- 仅更换表示模块时，保留当前Actor/Critic任务头与PPO、local_outcome_reward v1；不要引入论文私有的预测标签、内在奖励或冲突奖励。若保留这些原机制，则归入整套方法对比，单列差异。
- 预测器及历史窗口只使用训练期可见信息；禁止读取测试场景未来轨迹或需求。HAN原全局shortcut、时序方法额外历史都需单独说明，避免隐藏增加可见范围。
- 训练1500轮（42–1541），验证4000–4015，主表latest；正式测试4100–4199，所有方法逐场景配对。原论文数值不与本项目直接合表。
- 主指标保持用户已定口径：匹配成功率、MCS+FCS对EV净收益、匹配前等待、MCS空闲、FCS完全空闲；独立保存三个收益组成项和MCS实际移动总成本。
- 复现名称写清“完整方法”或“模块适配”。不能把普通GAT-PPO叫作TapFinger，不能把固定High+PPO叫完整MFHRL，也不能把力场排序叫完整PS-IMCS。

## 本轮未纳入正式候选的方向

- [AdapMCS：Adaptive Dispatching of Mobile Charging Stations using Multi-Agent Graph Convolutional Cooperative-Competitive Reinforcement Learning](https://research.uni-hannover.de/en/publications/adaptive-dispatching-of-mobile-charging-stations-using-multi-agen/)，SIGSPATIAL2024，DOI 10.1145/3678717.3691262，直接涉及移动充电与图强化学习，但[CCF官方分类将SIGSPATIAL列为C类](https://www.ccf.org.cn/Academic_Evaluation/Cross_Compre_Emerging/)，故不纳入本轮A/B候选。可作背景阅读，不能为其套用MobiCom或INFOCOM等级。
- IEEE Access、Electronics、Energy、Applied Energy等检索结果，不依据影响因子或JCR分区纳入本轮CCF A/B清单；也不将IEEE品牌等同于CCF等级。
- MobiCom伴随Workshop、Demo、Poster和WiP论文不按主会A类长文计；本轮SpaceSched用主会官方名单核验。
- LPPO（A4）保留为直接相关候补，取得全文后再确认预测输入、PPO结构、状态与动作定义以及作者代码；本轮不把摘要级细节写成已完成复现的实现方案。

## 文件说明

- papers.csv：10篇候选与1篇候补的书目、等级、方法、适配判断、成本及证据深度。
- references.bib：对应11篇论文的参考文献条目；正式卷期年份与早期在线年份已在说明中区分。候补条目不表示已完成全文阅读。
- sources.json：官方等级来源与逐篇原始链接，便于后续复核。

