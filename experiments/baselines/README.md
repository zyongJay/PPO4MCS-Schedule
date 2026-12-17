# Baselines：统一物理场景与业务指标

当前对比主表见[五款基线统一指标](comparison/results/fixed100_latest_with_greedy_seeds4100_4199_20261022/REPORT.md)。
Nodeonly仅展示屏蔽四项统计后的第1500轮latest；Nodeonly、Random、Static、Greedy-emergency、Greedy-gap使用相同4100–4199场景和业务指标。
五个主指标、MCS cost合计及净收益三项分解均保存在该目录的逐场景与汇总CSV/JSON中。

Greedy-emergency在相同合法TopK中按既有紧急度选EV，Greedy-gap按EV.need_power最大选EV；
无合法quasi才Stay，不训练、不构建观测或图、不计算reward。实现及独立结果见`greedy_emergency/`、`greedy_gap/`；共享物理适配及检查见`greedy_common/`。

参考主方法为`XORSGCN + PPO + local_outcome_v1 + 几何辅助lambda=0.01`。
两项规则基线只对齐物理规则、候选动作、全局匹配与固定High补能，不计算学习reward。
`nodeonly/`已实现独立节点MLP + PPO + local_outcome_v1；`handcrafted/`已实现5维MCS/6维候选手工特征、32维表示及同一距离任务头，使用相同reward和纯PPO损失。详见各自README。
下述“不构建观测、不计算reward”针对Static和Random。NodeOnly训练需要节点输入、Critic和局部reward；正式测试只运行Actor。

| 项目 | Static | Random |
| --- | --- | --- |
| Serve动作 | 直接Stay | 在Stay+最多K−1个合法quasi ID中均匀采样 |
| 候选处理 | 仅检查候选有无，用于原High的无候选阶段终止 | 原能量过滤、紧急度/距离/ID排序、Top-K |
| 当前K | High沿用原候选有无定义 | 10；不足时使用实际合法动作，不创建padding |
| 补能及服务 | 原固定High、RechargeMatcher、全局IEV匹配、赴约及充电 | 同左 |
| 观测/训练数据 | 不构建 | 不构建 |
| reward及信用归属 | 不计算、不记录 | 不计算、不记录 |

Static允许正常补能移动，区别于旧版禁止补能的NoSchedule。
Random在有quasi时也可Stay，区别于历史排除Stay的random-walk。

`static/policy.py`不需要输入；`random/policy.py`只接收当前合法候选ID与一个uniform，返回候选ID。
不创建神经网络特征、全局状态、图快照、概率/log_prob/value占位、PPO buffer、reward账本或反事实奖励诊断。
Random使用`default_rng(SeedSequence([scenario_seed, step, mcs_id, 0])).random()`，
将[0,1)等分为合法动作数个区间；每个合法动作概率为1/N，不消耗全局仿真随机流。
无合法quasi时只有Stay。

`common/environment.py`直接调用原World.update/step_finish/match_and_get_neibor，
使用原物理代价矩阵、Hungarian求解器和实体set_target绑定，省去LocalMatcher中的反事实奖励诊断及学习事件账本。
World内部必须保留的兼容查询返回零/空字典，不进入reward计算入口。
固定High复用原high_mode、FixedHighPhase、advance_phase与phase_end_reason，补能仍由原RechargeMatcher执行。
补能阈值40kWh，Serve安全域被屏蔽时强制补能；无槽时等待并重试；阶段时钟包括忙碌行驶/充电时间。
保留Serve option ID是为了同一阶段内的匹配资格，不保存Low学习决策ID或归因记录。

从`/srv/AI_projects/zyongjay/PPO_v10`运行：

```bash
.venv/bin/python -m unittest discover -s experiments/baselines/common -p test_baselines.py -v
.venv/bin/python experiments/baselines/static/evaluate.py
.venv/bin/python experiments/baselines/random/evaluate.py
```

后续测试统一采用4100–4199这100个固定种子，正式测试按顺序每场景200步。
formal要求完整100场景，smoke/diagnostic只允许该集合的子集。详见`TEST_PROTOCOL.md`。
`--purpose smoke --seeds 4100 4101`用于冒烟检查；`--output-dir`可指定本模型results内的新目录。
不再提供dump-actions/dump-events选项，也不保存每车reward、reward事件或逐决策轨迹。

输出仅为`manifest.json`、`scenarios.csv`、`summary.csv`、`summary.json`、`completed.json`。
记录成功率、延迟、系统EV充电净收益、服务提供方数量、正常/未解决EV数量和实际移动成本等业务指标。
业务利润/能耗是原物理记账，不是RL reward；口径与当前主模型一致。
配置、数据/源码哈希及初始物理场景哈希用于复现；不为这些哈希构建观测或策略图。
场景间标准差使用ddof=0。运行前后校验参考源码及数据；原主模型的183个源码文件保持不变。

2026-10-22：修订后8项测试通过（7.940秒）。测试将观测构造、图快照、Ledger初始化和反事实奖励诊断入口设置为直接报错，
两种基线仍完成完整200步；逐步与原Engine下的相同规则比较物理命令、位置、电量、服务/充电状态、FCS占位、High阶段和业务指标，全部一致。
Static/seed6000为1314次Serve决策，Random/seed6001为1171次；这些计数仅用于测试，不写入正式评测结果。

历史冒烟结果位于各模型`results/smoke_physical_only_seeds6000_6001_20261022/`。
此前带reward诊断的旧冒烟结果已移至各自`results/archive_with_reward/`，保留原文件作为历史，后续入口不再生成这些记录。
后续正式评估结果按`formal_seeds4100_4199_*`命名，保存在各模型的results目录。

2026-10-22正式测试完成：Static与Random均使用完整4100–4199、每场景200步。
结果分别位于`static/results/formal_seeds4100_4199_20261022/`和`random/results/formal_seeds4100_4199_20261022/`。
已核对100个种子有序且唯一、逐场景初始物理状态/轨迹哈希一致、业务汇总与逐场景均值一致、源码及产物哈希无变化。
更新后的固定场景检查及物理一致性检查共10项测试通过；没有训练、模型观测或reward记录。

| 正式100场景 | 成功率 | 平均延迟/min | 平均系统EV充电净收益 |
| --- | ---: | ---: | ---: |
| Static | 71.1324% | 9.5671 | 6903.75 |
| Random | 77.7290% | 7.7066 | 6929.50 |

2026-10-25：新增`gat_d3qn/`，将TMC文献的GAT+Dueling Double DQN适配为参数共享的逐MCS决策，复用当前环境与local_outcome_v1。按用户选择只用TD损失，GAT端到端训练，无重构辅助项；详见该目录README。正式训练/固定100场景评测采用独立入口与结果目录。

2026-10-25：新增`sa_madrl_m_original/`，适配组内TMC 2024论文的MCS单侧调度。使用原文式20–22三维平均场观测和式24奖励、参数共享在线Q学习、每10物理步硬同步目标网络；动作接入当前Stay+安全quasi TopK10。底层仿真和业务测试口径保持一致，不使用local_outcome_reward；适配边界与原文未交代细节见该目录README，验收记录见VALIDATION.md。

2026-10-26：按用户要求更名为`sa_madrl_m_original/`，修复服务/补电中断后旧意向未失效的问题；模型标识改为`SA-MADRL-M-original`，新schema为v2。修复前训练和测试原样归档到该目录`results/archive/pre_intention_fix_20261026/`，不与修复版结果混用。

2026-10-27：实现新的`sa_madrl_m/`，采用末4项计数置零的MCS/EV/FCS原始节点、按候选位置归一化的三类平均场、完整local_outcome_v1和结算后普通Q学习。76维候选输入，76→20→20→1共享Q网络，无图/可学习注意力/辅助项；FCS是资源状态汇总，不新增RL智能体。与使用论文观测/reward的`sa_madrl_m_original/`完全独立。
