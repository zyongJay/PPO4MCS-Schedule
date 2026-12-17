# AdapMCS 文献调研与当前 MCS–EV 场景适配评估

> 后续更新：用户已提供论文全文。关于 ADR/MAC、构图、动作和指标的待核实内容，现以同目录 [FULLTEXT_COMPARISON.md](FULLTEXT_COMPARISON.md) 的全文核查为准；下文保留为收到 PDF 前的初步调研记录。

调研日期：2026-11-13。本文是调研与适配评估，不是已经完成的论文复现；未改动模型、环境、历史结果，未启动训练或测试。

## 结论

AdapMCS 在任务主题上高度相关，值得保留为方法对比候选。公开作者材料确认它使用图神经网络与多智能体强化学习，完整配置记为 MAPPO + ADR + MAC，因此算法框架与当前项目存在衔接点。

但本次没有获得可读论文全文，作者公开仓库当前也未包含模型或训练源码，不能据此制定忠实到图构造、逐层网络和模块公式的复现方案。当前判断是：**在本环境中实现其方法的适配版本具有可行性；能否保持原方法核心机制，须核对全文；目前不应把普通 GCN + MAPPO 命名为 AdapMCS。**

此外，CCF 官方交叉/综合/新兴分类页面将 SIGSPATIAL 列在 C 类。该论文不满足此前“CCF B 及以上”的筛选条件。这不影响按本次明确要求进行技术调研，但若这一等级条件仍作为最终入选门槛，应将其作为补充方法或相关工作。[CCF 分类](https://www.ccf.org.cn/Academic_Evaluation/Cross_Compre_Emerging/)

## 已核实的论文与作者材料

文献：Shimon Wonsak, Nils Henke, Mohammad Al-Rifai, Michael Nolting, Wolfgang Nejdl. Adaptive Dispatching of Mobile Charging Stations using Multi-Agent Graph Convolutional Cooperative-Competitive Reinforcement Learning. ACM SIGSPATIAL 2024, 410–420. DOI: [10.1145/3678717.3691262](https://doi.org/10.1145/3678717.3691262)。作者机构页面标注出版日期 2024-11-22，会议日期 2024-10-29 至 11-01。[机构出版记录](https://research.uni-hannover.de/en/publications/adaptive-dispatching-of-mobile-charging-stations-using-multi-agen/)

论文摘要确认：研究 MCS 自适应调度，结合 GNN 与多智能体 RL，关注需求时空迁移下的服务与运营表现。它与本项目的主动预调度问题有较强主题联系，但摘要没有给出具体图构造或动作公式。[论文摘要](https://research.uni-hannover.de/en/publications/adaptive-dispatching-of-mobile-charging-stations-using-multi-agen/)

作者仓库：[Shimon-W/AdapMCS](https://github.com/Shimon-W/AdapMCS)。当前默认分支 main 对应 commit `389ae930279deec7d7a0f9c739f8f05a284c7053`，递归目录共 6 项：README、assets 目录及 4 个图表文件；没有 Python 模型、训练器或仿真程序。README 虽自称 PyTorch/PyG implementation，当前目录内容尚不能支撑直接运行复现。这里只描述本次查询的默认分支，不声称其他未查询历史版本一定没有代码。

README 还确认：完整配置为 MAPPO + ADR + MAC；Hamburg 补充实验含两个 CSO、150 个站点、10 个 MCS，训练 7000 iterations；请求数被汇总为局部观测的需求标量。7000 iterations 不能直接等同于本项目 1500 episodes。这些是作者补充材料，不能替代正文对算法的定义。[固定版本 README](https://github.com/Shimon-W/AdapMCS/blob/389ae930279deec7d7a0f9c739f8f05a284c7053/README.md)

ACM 页面及 PDF 在本次访问返回 403；OpenAlex 和 Semantic Scholar 元数据没有提供可访问开放全文地址。机构出版页仅列 DOI。故本文没有假装已经阅读全文，也不展开 ADR、MAC 的全称或公式。

## 适配分析所依据的本地版本

遵循 `../../AGENTS.md` 的 2026-11-08 约定：后续比较默认采用 `legacy_environment/` 恢复环境及已登记的历史权重，不擅自替换成修复后的主源码环境。

当前扩展比较清单中，OURS 已登记为 **XORSGAT**（`xor_attention_candidate_cross_channel`），不是早期“XORSGCN + 几何辅助项 λ=0.01”版本。其配置启用四项邻域统计，`edge_coef=0`、`success_coef=0`、无辅助目标。适配时要先以具体版本定义对照，不能混用早期 noprior 或几何辅助项版本的说明。

| 本地证据 | 对适配的意义 |
|---|---|
| `legacy_environment/README.md` | 默认 300 EV / 10 MCS / 5 FCS、200 步；模型按独立进程评测 |
| `extended_results/compared_models_checkpoints/manifest.json` | 当前比较主体及冻结权重的真实登记 |
| `legacy_environment/experiments/candidate_cross_channel_v1/results/xor_attention/config.json` | 当前 OURS 的原始特征开关、PPO-only 及训练参数 |
| `legacy_environment/demo/observation.py:68` | 安全过滤发生在紧急度排序和 TopK 截断之前；动作含 Stay 与最多 9 个 quasi |
| `legacy_environment/experiments/local_outcome_v1/lo_env.py:59` | 固定 High 的 Serve/Recharge 与 40kWh 阈值；Low 只控制预调度目标 |
| `legacy_environment/experiments/local_outcome_v1/lo_env.py:99` | 多 MCS 共同采样、统一物理推进；Low 决策不直接取代 IEV 全局匹配器 |
| `legacy_environment/experiments/local_outcome_v1/lo_reward.py:65` | 局部奖励账本及真实经营成本、服务/失败事件归属 |
| `legacy_environment/experiments/mean_gcn_ppo_only_local_outcome_v1/po_rollout.py:30` | 按 MCS/Serve 分组，按实际时间间隔折扣并计算 GAE |
| `legacy_environment/demo/global_signed_graph_v15.py:39` | 供给–EV 正关系、供给–供给及 EV–EV 负关系；定义没有使用 CSO 归属 |
| `legacy_environment/experiments/candidate_cross_channel_v1/model.py:44` | 当前 Actor 使用候选交叉通道读出、330→64→32→1 的 MLP 打分 |
| `legacy_environment/experiments/baselines/gat-mappo/model.py:12` | 已有替换图编码器并保留旧 PPO 任务头的实际接口，但任务头属于较早距离打分版本 |

## 主要可行性与差异

### 1. 多智能体与训练框架：可衔接，但不能只看 MAPPO 名称

作者材料确认 MCS agent 和 MAPPO，本项目也有参数共享 MCS 策略、Critic、PPO 更新和批量采样。因此无需为“多个 MCS 同时决策”重建一套仿真框架。

但 MAPPO 名称相同，不代表共享范围、Critic 输入、优势归属或动作生效时机相同。当前项目以 MCS/Serve 轨迹和延迟局部事件计算回报；原文是否使用全局团队回报、CSO 回报或其他竞争回报，尚不能确认。若统一使用本项目 reward，应明确标记为环境适配，不声称复现原奖励。

### 2. 需求表示：存在确实的信息粒度差异

作者 README 明确请求被汇总为局部需求标量；当前项目保留 EV 节点及其状态，并在候选中逐个比较 quasi。这意味着移植时需要核对它在哪个空间范围统计需求、是否区分能量缺口与紧急度、统计窗口和归一化方式。

不能直接把“标量需求”当作“原文节点数一定不含 EV”的证据，也不能擅自把其节点指定为网格/区域。最终节点、边与需求统计的关系仍须正文确认。适配所用统计只能来自当前已观测信息，不能读取未来轨迹或测试场景的未来需求。

### 3. 动作空间：决定改动程度的关键未知项

本项目学习动作是 `Stay + TopK quasi`，用于主动接近潜在需求；正式 IEV 服务继续由全局匹配器决定，补电继续由固定 High 和 RechargeMatcher 决定。

需要核对原文选择的是站点、区域、连续坐标还是单个请求，是否包含充电/移动/等待联合决策。若是区域部署动作，将其直接替换为 quasi 目标会改变动作语义。比较方案应保持本项目物理规则，适配其输出到同一合法候选，但必须披露这种动作适配及其影响。不能在未知原定义时宣称只是更换一层输出维度。

### 4. 合作—竞争与符号图：不能从题目推断属于无符号图

作者补充实验确有两个 CSO。正文尚未取得，不能确认竞争/合作是在运营商回报、图边类型、双图聚合、注意力分支还是多种机制中实现。

当前项目的正负关系描述供需连接和共享资源竞争，与运营商归属不是同一语义。即使全部车辆由同一平台统一调度，车辆争夺同一批需求、FCS 槽位等资源竞争仍可能存在。不能未经核对便将其竞争分支删除，也不能随意创建两个运营商以填补原文输入。

若全文显示原文已分别建模竞争和合作，它更适合作为“另一种关系建模/消息传播方法”的对照。届时能讨论的差异可能是 XOR 路由和高阶关系传播，而不应声称“只有我们考虑竞争”。如果原文也使用符号关系，应如实归类，不能将其包装成无符号 GNN。

### 5. 当前 Actor 与历史 GAT-MAPPO 的任务头已经不同

早期 `lo_model.py` 是归一化距离打分 + 关系偏置 + Stay 分支；当前登记 OURS 使用候选需求/供给读出和跨通道交互。直接把 AdapMCS 编码器接入早期距离头，与当前 OURS 比较，将同时改变图编码器和任务头。

因此：整个论文方法的外部基线可保留论文自己的头；若实验目的仍是单独归因“输入表示”，应为对照设计一致且不预设 XOR 的公共读出。不能任意把无 B/U 通道的输出硬解释为两个 32 维物理通道；也不应仅靠补零或复制满足尺寸后，宣称任务头完全公平。

### 6. 实验结果不可直接搬来比较

作者仓库的百分比改善、站点服务指标与本项目 EV 充电成功率、总净收益、等待/空闲时长具有不同场景和口径。论文更关注需求迁移，不意味着它必然优于或弱于本项目。

要进入本项目结果表，必须在同一 legacy 场景和业务统计器中重训、重测。原论文训练迭代数与本项目 episode 数不能简单一一对应；至少比较环境交互步数、有效决策数及验证集学习曲线，避免以未收敛基线证明优势。测试集不用于选择结构、调参和挑 checkpoint。

## 建议采用的实验定位

建议把目标定为 **AdapMCS-adapted：在统一 MCS–EV 环境中适配原论文核心方法**，取得全文并确认核心机制后再实施。

应保持：legacy 环境物理、EV 运动、全局 IEV 匹配、固定 High 与补电、安全检查、候选构造及执行时机；采用统一 local_outcome_reward v1 和业务统计口径。原文模型的观测/关系构建、图模块、ADR/MAC 及 Actor/Critic 应逐项注明保留或适配；不能未读定义就删除 ADR/MAC。如果其中某模块只能通过改动被固定的环境规则保留，需要在实施方案中显式说明冲突并判断它是否仍能代表原方法。

对原始特征可用信息进行公平对齐：当前登记 OURS 已启用四项邻域统计，不能默认新基线继续 noprior。统一可观察信息不要求不同模型具有相同特征张量，但应披露哪些信息被聚合、哪些信息未被提供。

如另做“纯表示对比”，将其单独命名为图编码器对照，统一特征、候选、PPO、reward、训练预算和公共任务头。它可以解释机制，但不能取代完整 AdapMCS 方法基线。现有 GAT-MAPPO 已覆盖一种一般无符号图 + PPO 对照，新增模型应带来原论文独有机制。

正式评测仍预留使用 4100–4199；与既有表按实际初始状态哈希核对场景，不只核对 seed。记录环境和模型源码、权重哈希、场景参数和 checkpoint 选择规则；新结果独立保存，不覆盖历史目录。统计器采用当时确定的统一口径，不能直接套用论文 README 表格中的 CWT、CSV 或相对收益数字。

## 开始忠实方法适配前，需要正文解决的具体问题

1. agent 和图节点的对应关系；边定义、权重、动态更新、邻居范围及竞争/合作语义。
2. ADR、MAC 的准确全称、公式、接入位置；是否参与 reward、动作、网络或训练损失。
3. Actor/Critic 逐层结构、参数共享、是否使用历史序列、需求统计窗口。
4. 动作对象和维度、Stay/等待、移动中是否重选、何时重新决策、忙碌 agent 的处理。
5. 电池、补电与充电容量约束，是否与本项目的固定 High/全局匹配规则冲突。
6. 多 CSO 的组织方式、竞争目标与奖励，以及在统一平台场景的合理退化方式。
7. PPO/MAPPO 训练细节、迭代与采样预算、超参数、终止及 bootstrap 规则。

在上述定义缺失时，参数量、具体工期、可达到的成功率以及与 XOR 方法的优劣均不作定量承诺。需要论文 PDF 或包含完整方法的作者材料，才能给出可执行的最终复现方案。

## 复核资料

- [作者机构出版页](https://research.uni-hannover.de/en/publications/adaptive-dispatching-of-mobile-charging-stations-using-multi-agen/)
- [DOI](https://doi.org/10.1145/3678717.3691262)
- [作者仓库固定版本](https://github.com/Shimon-W/AdapMCS/tree/389ae930279deec7d7a0f9c739f8f05a284c7053)
- [作者仓库目录 API](https://api.github.com/repos/Shimon-W/AdapMCS/git/trees/389ae930279deec7d7a0f9c739f8f05a284c7053?recursive=1)
- [CCF 分类](https://www.ccf.org.cn/Academic_Evaluation/Cross_Compre_Emerging/)
- 作者 README 的版本及 blob SHA 记录在 `evidence.json`，不复制整份原文。
- `evidence.json`：来源、访问结果和所查本地代码 SHA256；未修改原实验清单。
