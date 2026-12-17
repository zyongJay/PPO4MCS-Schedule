# EV reset 轨迹错配与绕行距离口径核查

核查日期：2026-11-05，Asia/Shanghai。

结论：当前 `experiments` 中 OURS 及对比学习模型的训练物理环境存在
初始化后 reset 导致 EV 位置与轨迹错配的问题。早期 v10–v15 使用的
`demo` 环境也包含同一逻辑。新绕行统计修正了几何计算，但没有修复
仿真环境，也没有重算匹配、充电量、收益或训练奖励。

本次只运行初始化/reset 诊断，没有训练、策略 rollout 或修改物理代码。

## 1. 新旧绕行量的精确关系

设匹配时的实际 EV 位置为 `p`，当前索引对应的轨迹点为
`t = track[track_index]`，下一轨迹点为 `u`，充电点为 `c`。
`d` 表示代码中的球面距离，以下统一使用 km。

```text
旧：D_old = d(p,c) + d(c,u) - d(t,u)
新：D_new = d(p,c) + d(c,u) - d(p,u)

D_old - D_new = d(p,u) - d(t,u)
```

- 当 `p=t` 时，两者相同。
- 当实际位置与当前轨迹点不一致时，两者可能不同；旧量可能偏大、偏小，甚至为负。
  没有负数不能证明位置和轨迹一致。
- 新量是“从当前实际位置出发，经充电点到下一路点”的计划增量距离；
  它没有修复下一路点属于错误轨迹的问题，也不是物理完成充电后的里程计。
- 当前新旧图均按每场成功匹配 EV 数量作分母（包括 reset 阶段匹配），
  然后对100场的场均值等权平均。不是将所有场距离总和除以匹配数总和。

代码：`demo/matching.py:172` 是旧公式；
`extended_results/evaluation_v2/detour.py:21` 在匹配发生时另存新公式的结果，
随后将全部原参数传给原来的 `EV.set_target`。

在 OURS 原生 EV300/MCS10/FCS5、100场已保存结果中：

| 项目 | 数值 |
| --- | ---: |
| 旧口径的场景等权均值 | 1.9921050193 km/匹配EV |
| 新口径的场景等权均值 | 1.8463102368 km/匹配EV |
| 出现负旧绕行量的场景 | 3/100 |
| 负旧绕行量的匹配EV记录 | 3 |

这些数字来自现有场景 CSV，没有重新仿真。

## 2. reset 错配的原因

`demo/world.py:137–177` 的 `init_world()`：

1. 按 seed 打乱 CSV 行序。
2. 对各行抽取初始电量。
3. 遇到 `remain - distance * POWER_UNIT >= 0` 时跳过该行。
4. 仅使用通过筛选的行，依次构造 EV；位置、完整轨迹、总里程、终点均来自该行。

`demo/world.py:217–225` 的 `reset_world()`：

1. 重设相同 seed，恢复同一打乱行序。
2. 对第 `idx` 辆 EV，直接读取**未筛选行序**的第 `idx` 行。
3. 仅将该行起点与新电量传给 `ev.reset()`。

`demo/core.py:236–251` 的 `EV.reset()`：

- 更新 `pos`、`last_pos` 和电量。
- 将 `track_index` 设为0。
- 保留构造时的 `track`、`destination`、`total_distance`。
- 使用保留的总里程与 reset 电量计算 `need_power`。

所以即使两次 shuffle 完全一致，只要前面出现被过滤的 CSV 行，
后续“第 idx 辆 EV”和“第 idx 个原始 CSV 行”就不再表示同一辆车。
这是两套行选择规则没有共享轨迹身份造成的错配，不是随机种子失效。
`reset_world()` 的“保留实体当前位置/电量”注释也与实际实现不符。

## 3. 运行复现

在默认 EV300/MCS10/FCS5 配置下，观察 `init_world()` 实际采用的 CSV 行号，
随后直接调用原始 `reset_world()`，没有改变代码或随机数消耗。
CSV 行号为 pandas 的从0开始索引。

| seed | 初始化时位置与轨迹不一致 | reset后位置与轨迹不一致 | reset后位置到轨迹起点平均距离（全部300辆） |
| ---: | ---: | ---: | ---: |
| 42 | 0/300 | 295/300 | 9.384465 km |
| 4100 | 0/300 | 299/300 | 9.715290 km |
| 4199 | 0/300 | 296/300 | 9.661273 km |

MFCSCN 的独立 `environment/physics/world.py` 副本，在以上三个 seed 下得到相同结果。
这些数量是三场初始化/reset 的诊断，不是对所有训练场景的比例估计。

逐EV证据：`per_EV_reset_evidence.csv`，含构造行号、reset行号、原轨迹起点、
reset位置、保留总里程、reset行总里程和位置偏差。

## 4. experiments 训练环境

OURS 当前训练调用链：

```text
candidate_cross_channel_v1/train.py
  → candidate_supply_demand_v1/train.py
  → xor-attention/train.py
  → xa_rollout.collect（转发 po_rollout.collect）
  → lo_env.Engine
  → demo.world.World(seed)
  → World.reset_world()
  → match_and_get_neibor()
```

运行时检查确认 collector 来自 `po_rollout`、Engine 来自 `lo_env`，
World 来自 `demo/world.py`。用训练 Engine 和 seed42 实例化后，
295辆EV仍有位置/轨迹错配；该阶段已经发生3次服务匹配，尚未执行策略动作。

相关对比训练实现：

| 模型 | 训练物理环境来源 |
| --- | --- |
| XORSGAT / OURS | `local_outcome_v1/lo_env.Engine` → `demo.world.World` |
| GAT-MAPPO | `gat_d3qn.environment.TrainingEngine` → `nodeonly.environment.NodeTrainingEngine` → 同一World |
| handcrafted(4prior)（实际NodeOnly） | `nodeonly.environment.NodeTrainingEngine` → 同一World |
| SA-MADRL-M-optimized | `NodeTrainingEngine` → 同一World |
| GAT-D3QN-original | `nodeonly.inference.InferenceEngine` → `common.environment.RuleEngine` → 同一World |
| MFCSCN | `mfcscn.environment.engine.create_world` → 独立physics.World副本；存在相同reset逻辑 |

已核对这六款注册模型的训练 `config.json` 中相关物理/环境源码 SHA256，
均与当前源码一致。因此，对这些冻结 checkpoint，判断依据包括训练配置中
保存的源码身份，不只是当前同名文件。完整核验字段见 `evidence.json`。

## 5. 早期 training_results_v10–v15

当前训练入口中的环境继承关系：

| 版本 | 环境入口 |
| --- | --- |
| v10 | `demo/train.py` → `environment.MultiAgentEnv` |
| v11 | `V11MultiAgentEnv` → `V12MultiAgentEnv` → `MultiAgentEnv` |
| v12 | `V12MultiAgentEnv` → `MultiAgentEnv` |
| v13 | `V13MultiAgentEnv` → `MultiAgentEnv`，替换奖励构造器 |
| v14 | `V14MultiAgentEnv` → `MultiAgentEnv`，替换观测构造器 |
| v15 | `V15MultiAgentEnv` → `V14MultiAgentEnv` → `MultiAgentEnv` |

基础 `MultiAgentEnv.__init__` 创建 World，`reset()` 调用同一个
`world.reset_world()`。基础训练采集器也明确执行“构造环境 → env.reset()”。
逐个实例化当前六类环境并执行原生 reset，seed42均复现295/300辆位置错配。

另外读取 Git 历史，而非仅推断当前代码曾用于早期训练：

- `ef0052d`，2026-09-07，v10时期提交。
- `8ef562d`，2026-09-29，v15时期提交。

两个提交均包含“构造时过滤CSV行、reset使用未过滤前缀、EV.reset保留轨迹/总里程”
的组合，基础采集器均调用 `env.reset()`。原始 Git 文件副本和SHA256保存在
`historical_source/<commit>/`。

证据边界：v10–v15的 `training_config.json` 没有保存完整源码哈希或逐次运行
源码快照，且v10记录的原始输出路径来自Windows。因此可以确认其环境实现和
两个时期的仓库源码都存在该缺陷，但不能把本次检查表述成对每个历史训练进程
磁盘内容的逐字节还原。也没有重新运行历史模型训练。

## 6. 对结果解释的影响

该问题进入了环境的实际状态：

- EV 位置和旧轨迹起点不一致；后续沿保留轨迹移动会引入异常首段移动。
- `need_power` 仍由旧轨迹总里程与reset电量决定。
- 旧绕行量用于 `planned_charge_power = need_power + POWER_UNIT * detour`，
  参与MCS可行性约束、服务订单充电量、时长和收益，并可能影响后续奖励与策略学习。
- 不是所有EV都会在错配状态下匹配：车辆移动后可能重新落到保留轨迹上。
  因而295/300的位置错配不等于295次错误服务，也不意味着所有旧绕行量都会为负。
- 新 `avg_ev_detour_distance_km` 只在匹配时采集另一项几何量，
  仍沿用原环境产生的匹配与状态。它无法反推出修复环境后的成功率、利润或策略排序。

现有实验在共同的历史实现下仍可复现，但不足以证明修复后的物理环境中
相对表现保持不变。后续若修复，应先明确 reset 的语义：
保留同一批轨迹时，应保存并使用各EV的原始行身份/起点；
若要换一批轨迹，则需同时替换位置、完整轨迹、终点、总里程及派生状态。
单独把 `pos` 改到旧轨迹起点不能替代一份明确的场景生成协议。

建议为修复后的环境建立独立版本与结果目录，先测冻结模型的迁移表现，
如需主张在修复环境中的学习效果，再进行相应训练和测试；保留现有基线结果。
本次没有修改训练环境、匹配公式或已有指标。

## 7. 复查方式

```bash
cd /srv/AI_projects/zyongjay
PPO_v10/.venv/bin/python -B PPO_v10/docs/reset_track_audit_20261105/reproduce.py
```

`evidence.json` 保存运行时来源、三场诊断、六个训练环境适配器、六款注册模型
相关训练源码哈希、Git历史和现有新旧绕行统计。
脚本前后检查物理源码及数据集哈希，结果为未改变。

## 8. 同次目录改名

OURS实际结果目录已改为：
`extended_results/xor_attention_candidate_cross_channel/`。

更新了当前评测入口、规则基线参考路径、成本绘图入口、模型注册脚本/注册表、
相关文档和交接路径。旧 `xor_attention_candidate_supply_demand` 是指向新目录的
兼容符号链接，供不可变的历史路径/哈希清单及冻结快照解析，没有复制数据。

迁移前目录共2049个文件，修改了其中2个当前README；其余2047个文件逐个哈希相同。
修改前备份、变更哈希和验证记录：`../directory_rename_20261105/manifest.json`。
94个OURS配置和原7模型49配置/4900场可通过新入口正常加载；
9组成本图的数据路径均可解析，训练源码哈希检查通过。
