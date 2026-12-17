# 四类历史基线与当前 XORSGCN 的比较口径核查

核查日期：2026-10-22。仅新增本目录中的审查材料，没有修改模型、训练/评测入口、checkpoint 或历史结果，也没有启动训练或整批评估。

结论：四类基线均找到历史实现及结果，但不能把这些历史数字直接拼到当前 XORSGCN 表中。规则基线需要迁入统一评测；两类 RL 若作为当前特征方案的主对照，建议使用相同局部结果奖励重新训练。旧权重也可保留作历史方法复测，但不能据此声称只比较了特征表示。

这里用最近已完成的 `xorsgcn_edge_geometry_v1/results/formal`（32维、lambda=0.01、1500轮）作为具体接口核查参照，不代表替用户确定最终主方法。utility/v3 等保留版本也有独立实验身份；正式横向实验须固定其中一个 checkpoint 及其哈希。

**历史结果与对应文件**

下表为原文件记录，成功率是逐场景 `success/(success+failure)` 再取均值。收益是旧指标 `avg_mcs_profit`，延迟是旧指标 `avg_ev_charging_delay_min`，两者都不同于当前主表的计算口径。

| 方法/权重 | 场景 | 成功率 | 旧平均MCS收益 | 旧平均延迟/min | 结果文件 |
| --- | --- | ---: | ---: | ---: | --- |
| NoSchedule | 1001–1050，50个 | 66.0823% | 222.54 | 25.9416 | [summary](../../test_results_v10(origin.v16)/evaluation_summary.csv) |
| NoSchedule另一旧批次 | 1001–1020，20个 | 67.4967% | 226.83 | 26.2484 | [summary](../../test_results_v6/evaluation_summary.csv) |
| Random，全部安全quasi | 1050–1099，50个 | 78.7953% | 409.00 | 24.1162 | [summary](../../test_results_v12/v12_summary.csv) |
| v15_nodeonly，第300轮 | 1050–1099，50个 | 76.1716% | 382.68 | 24.4357 | [summary](../../test_results_v15_nodeonly/v15_nodeonly_summary.csv) |
| v15_nodeonly，第1000轮 | 1050–1099，50个 | 77.6203% | 401.94 | 24.2428 | [summary](../../test_results_v15_ablation/episode1000_four_models/four_models_ep1000_summary.csv) |
| v15_nodeonly_outcome_reward，best第776轮 | 1050–1099，50个 | 77.2049% | 389.08 | 24.3715 | [summary](../../test_results_v15_nodeonly_outcome_reward/v15_nodeonly_outcome_reward_summary.csv) |
| v15_nodeonly_outcome_reward，第1000轮 | 1050–1099，50个 | 77.6240% | 398.56 | 24.2991 | 同上 |
| v10_onlylow，历史best第176轮 | 1050–1099，50个 | 83.5405% | 431.51 | 24.0813 | [summary](../../test_results_v12/v12_summary.csv) |
| v10_onlylow，第1000轮 | 1050–1099，50个 | 83.6459% | 434.04 | 24.0407 | [summary](../../test_results_v10_onlylow_ep1000/v10_onlylow_ep1000_summary.csv) |
| Random，全部安全quasi，后期复测 | 1001–1020，20个 | 79.0864% | 406.70 | 24.4306 | [summary](../../test_results_random_walk_topk10/evaluation_summary.csv) |
| Random-walk，Top-K quasi | 1001–1020，20个 | 79.2731% | 409.20 | 24.3649 | 同上 |

更早的 v14_nodeonly：best第192轮为77.4382%，第300轮为77.9189%，也是1050–1099的50场景；见 [summary](../../test_results_v14_nodeonly/v14_nodeonly_summary.csv)。它与v15属于不同旧架构，不能混用名称。

本目录 [historical_results.csv](historical_results.csv) / [JSON](historical_results.json) 提取了上述13条记录及绝对来源路径、权重路径、标准差、成功失败数量。已逐条核对场景种子唯一性、场景数，以及成功率/收益/延迟均值与逐场景CSV一致。表中跨批次数字仅作历史回顾，不是已完成的配对横向比较。

**1. 静止不调度：实现符合描述，但历史版本还禁止补能**

[NoScheduleDecisionPolicy](../../demo/test.py#L622) 对空闲MCS始终发Wait，不主动选择quasi，不申请Recharge；IEV继续沿轨迹移动。环境的即时匹配器仍可把MCS分配给IEV，随后由仿真执行赴约及充电。因此其定义是“无主动预调度、无主动补能”，并非完全不参与服务。

依照用户“仅匹配成功后移动”的文字，可以保留这个严格版本。若未来需要“只去除预调度、保留统一补能”的对照，应另命名为Stay+Recharge，不能覆盖历史NoSchedule定义。两者回答的问题不同。

实现上需要给当前评测增加独立规则策略入口，复用相同World、物理匹配与指标。当前 [Engine.prepare](../../experiments/local_outcome_v1/lo_env.py#L94) 会为MCS分配固定High阶段，因而不能仅把Low固定为Stay就声称复现了历史NoSchedule：这仍会触发Recharge。

**2. Random：两个版本的动作域和High生命周期不同**

| 项目 | 历史RandomDecisionPolicy | 后期RandomWalkPolicy | 建议主横向基线 |
| --- | --- | --- | --- |
| Low选择域 | 全部通信范围内安全quasi，不截Top-K | 当前掩码内Top-K quasi | 使用当前RL完全相同的候选ID和掩码 |
| 有quasi时Stay | 不选 | 不选 | 若延续历史语义，仍不选，并明确记录 |
| 无quasi时 | Wait | Stay | 当前统一控制器的强制Stay |
| High | 每决策步检查补能，没有option状态 | 继承旧CheckpointLowAblationPolicy的option控制 | 复用当前Engine及环境时钟 |
| 随机数 | 独立random.Random，场景种子 | 同左 | 独立且记录，不改变场景/轨迹随机流 |

来源：[RandomDecisionPolicy](../../demo/test.py#L532)、[RandomWalkPolicy](../../demo/random_walk.py#L12)、[其父类](../../demo/greedy_maxneedpower.py#L34)。后期random-walk更接近当前RL，但仍继承旧生命周期，不能原封不动当作当前统一控制器。

旧 [test_actor.py](../../demo/test_actor.py#L357) 按策略决策次数推进duration，当前 [advance_phase](../../demo/serve_history_v15.py#L19) 按实际环境步推进，包括忙碌行驶/充电时间。须共用当前阶段结束规则，而不仅把阈值都设为40。High也包含“Serve被安全屏蔽时强制Recharge”，不只是remain<40；当前实现见 [high_mode](../../experiments/local_outcome_v1/lo_env.py#L56)。

若改为在全部合法动作（包括主动Stay）上均匀随机，这是另一个合理定义，但与历史Random-walk不同，必须另标识。

**3. Nodeonly：旧模型确实没有跨节点消息，但输入和学习框架已经过时**

[V15NodeOnlyEncoder](../../demo/v15_nodeonly.py#L28) 在每次forward前清零所有正负边字节，保留独立节点变换。因此“无跨节点聚合”的判断有代码依据；它并不是把原始向量直接交给线性策略，而是仍有节点MLP和逐节点残差变换。

| 项目 | 历史v15_nodeonly | 当前32维XORSGCN |
| --- | --- | --- |
| MCS/FCS/EV节点输入维度 | 14/8/12 | 18/10/13 |
| 含地址的packed观测宽度 | 9963 | 10313 |
| 节点编码 | 旧signed-attention模型清边，隐藏10维 | 32维输入，B/U各32维，输出64维 |
| Actor评分 | 旧v15打分头 | 32维归一化任务投影、距离logits和关系bias |
| Critic | 旧独立集中式Critic | 新局部任务Critic，20维全局状态和时间等context |
| 奖励 | 原v10 reward，或旧v14 outcome reward | local_outcome_v1独立局部账本 |

新旧特征定义见 [observation_v14.py](../../demo/observation_v14.py#L48)、[node_features_v15.py](../../demo/node_features_v15.py#L23)；新任务头见 [lo_model.py](../../experiments/local_outcome_v1/lo_model.py#L22)。实际checkpoint已检查，见 [inventory](checkpoint_inventory.json)。旧nodeonly Actor/critic分别35375/38395个state_dict参数，当前XOR分别19620/80673；不能仅凭隐藏宽度断言哪边容量更大。

把旧nodeonly直接输入当前观测会报 `10313 != 9963`。尤其不能仅给清边切片换个终点：节点字段顺序、编码器输入维度、策略头和checkpoint均不兼容。

作为当前方法基线，建议建立“独立节点MLP + PPO”：读取与当前方法约定一致的节点属性，仅向Actor提供本MCS和候选EV的独立表示，不进行邻居消息传递或全图读出；保留合法候选关系字段和固定High，使用同一局部reward/GAE重新训练。不要求它使用XOR双通道或几何辅助loss，也不要求精确同参数量；应报告容量和训练预算。

需要明确“原始特征”的含义：当前optimized节点特征每类都包含4项邻域数量统计（quasi、IEV、可用MCS、可用FCS槽）。保留这些列可称为“相同节点输入、无可学习消息聚合”；不能宣称“完全没有邻域信息”。若用户确实要求纯实体自身属性，则应去掉这些统计，并把这个信息范围差异写清楚，不能暗称与XOR输入完全相同。

**4. v10_onlylow：可保留方法结构，必须恢复真实手工观测**

原 [MCSLowActor](../../demo/network.py#L72) 使用3维self特征和6维candidate特征：紧迫度、距离、需求吸引、即时IEV吸引、MCS竞争、FCS竞争。具体公式在 [observation.py](../../demo/observation.py#L270) 与 [low_spatial.py](../../demo/low_spatial.py)。

当前 [XorTrainingObservationBuilder](../../demo/observation_v15_xorsgcn.py#L83) 的候选张量前6列是全零兼容槽，不计算手工特征；self字段也是图快照而非3维旧self。因此直接截取 `low_candidates[:,:6]` 会把手工基线变成零输入模型，self也不能直接传给旧Actor。

可行的对齐方式：在同一个World上独立调用旧ObservationBuilder或抽取其特征函数，构造真实3维self及6维candidate输入，按当前candidate_ids对应；保持当前候选ID、顺序、掩码、High阶段和执行器。手工特征只作为输入，不能为它重新启用旧空间塑形reward。其MLP方法结构可以保留，无须改造成XOR距离头。

当前Engine的NoLegacyReward兼容方法返回零，不应为了取手工特征把旧RewardBuilder整体装回World。观察特征可独立计算，物理执行和局部reward账本继续共用。

若只做历史方法复测，旧权重通过上述输入适配器可以评估；若要比较当前输入表示方案，则应在同一local_outcome reward和PPO流程下重训。统一测试代码不会追溯改变旧模型学到的目标。

**共同需要固定的训练和评测约定**

1. 场景与数据：相同轨迹文件、数据哈希、10MCS/300EV/5FCS、每站3槽、200步、同一初始化/匹配/移动/能耗/安全实现。固定checkpoint、源码与配置哈希，逐场景配对比较。
2. 种子：旧主表1050–1099对于1000轮旧模型不在其42–1041训练范围内，但落在当前1500轮XOR的42–1541训练范围内；更早1001–1050也有同样问题。不能简单让当前XOR在旧测试集重跑就叫独立测试。现有4000–4199结果含4000–4015验证场景，已另列184个未用于验证的场景。建议正式新增横向主表用冻结6000–6199，所有方法都重新推理；选择模型仅用验证集。
3. 动作域：当前Top-K=10，即Stay+最多9个quasi，排序和返程能耗过滤共用。旧checkpoint配置记录quasi容量4；部分旧评估未冻结运行时Top-K，不能只依据训练元数据断言每批历史测试的实际K。新实验必须在manifest记录实际K和候选生成版本。
4. 训练目标：nodeonly和手工特征PPO主对照使用相同local_outcome奖励、延迟信用归属、Serve内GAE和固定High；MLP与XOR保留各自方法结构。几何辅助项是XOR方法的一部分，不强加给MLP或规则方法。两种旧outcome命名相似不代表与当前local_outcome奖励相同。
5. 预算与选点：若主XOR为1500轮，两个PPO基线主对照也采用相同训练场景及1500轮预算、8轮/update、5 epochs、logical batch512/micro128、LR3e-4/5e-4、gamma .99、lambda .95、clip .2、entropy .01。旧best按rolling40训练成功率/收益挑选，当前best按固定验证集成功率容差0.001再比较净收益。统一选择规则，best与latest分列；后续若报告训练随机性，再使用配对的多个训练种子。
6. 业务指标：成功仍为is_charged即匹配成功，非物理充电完成；分母success+failure，并另列normal/no-outcome与活跃未解决数，不能将两种“未解决”字段混用。当前no_outcome_count还包含normal EV，旧ev_unresolved_count只统计活跃未成功/失败EV。
7. 延迟：旧test.py对全部EV取total_wait_time_min均值，包含匹配时记入的行驶/绕行/充电估计；当前metrics对已成功/失败EV取wait_time_steps×5的均值。同名列含义不同，不能混列或用固定比例转换。
8. 收益：旧avg_mcs_profit是单MCS已记账订单利润均值；当前total_ev_charging_net_profit是MCS+FCS面向EV的订单利润，扣实际非服务调度/补能行驶成本，排除FCS→MCS内部销售。旧汇总表无法直接换算为当前净收益，须在统一仿真中重测。
9. 时间/资源：若比较推理耗时，统一设备、线程、GPU同步和计时范围；包括各方法所需观测构造，随机/MLP不应无故支付全图GNN前向开销。收益与成功率置信区间按相同场景配对；它们不表示训练种子不确定性。

**实际核查与复现注意点**

在CPU上加载当前lambda=0.01第1500轮best，于seed4000运行200步（这是已用过的验证场景，仅作接口诊断）。全程1052次Serve决策，对比独立旧ObservationBuilder与当前观测的candidate_ids、Low mask、High mask，全部一致。当前保留的6列始终为零，而独立旧观测在978次决策有非零手工特征。

同一条轨迹：旧延迟25.4782分钟，当前延迟6.2153分钟；旧平均MCS记账利润453.7633，当前系统EV充电净收益7945.9276。当前结果成功250、失败38，与已有该场景记录一致。它证明指标差异确实存在，不是新旧策略产生的效果差异。详见 [runtime_probe.json](runtime_probe.json)。这一次接口诊断不能作为新基线性能评估。

历史v10_onlylow的83.5405%使用第176轮best，但现有同路径best_model.pt实际已是第804轮；不能用当前同名文件解释该旧结果。第1000轮文件仍存在。两个旧checkpoint的config.episodes还分别记录700/124等续训段长度，与checkpoint的总episode不同；三个旧训练日志均实际有1–1000轮、种子42–1041。轮次应以checkpoint metadata.episode及连续训练日志核对，而不是仅看config.episodes。

后续修改应放在独立横向比较目录，保留历史实现和结果。当前正式实验将demo与共享experiment源码纳入哈希清单；直接编辑这些旧文件还可能破坏已有checkpoint的严格恢复/评测校验。

建议最终方法命名：`NoSchedule`、`Random-TopK`、`Node-MLP-PPO`、`Manual-Feature-PPO`、已固定版本的`XORSGCN`。先完成统一接口和两个RL基线重训，再生成新的配对主结果表；本报告不将现有历史数值包装为这张新表。
