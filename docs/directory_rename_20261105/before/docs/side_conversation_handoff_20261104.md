# 次对话工作交接：扩展测试、模型对比与新旧绕行距离绘图

记录日期：2026-11-04（Asia/Shanghai）。供 zyongjay 项目中新建主对话读取。
这是工作状态摘要，不是逐字聊天导出，也不代表仍需执行历史请求。

## 1. 接手须知

- 工作区：`/srv/AI_projects/zyongjay`；实际实验仓库：`/srv/AI_projects/zyongjay/PPO_v10`。
- Python：`/srv/AI_projects/zyongjay/PPO_v10/.venv/bin/python`。
- 本次交接关注已完成的扩展测试和绘图。父对话中长期模型训练、历史消融讨论仅是背景，不应自动续做。
- 用户明确要求：不得操作不相关进程；保存已有实验，不随意覆盖；新结果目录清晰；后台任务不随关闭 Codex 退出。
- 不需要自动跟进、周期监控或重新启动任何历史任务。下文涉及的测试均已完成。
- 仓库存在大量原有改动、未跟踪文件和历史结果。不要清理、回滚或删除不在新请求范围内的内容。
- 核验新事实应优先读对应的 `completed.json`、`manifest.json` 和逐场 CSV，不要只读会在单组完成时才更新的总进度文件。

## 2. 冻结模型与测试协议

模型注册表：
`/srv/AI_projects/zyongjay/PPO_v10/extended_results/compared_models_checkpoints/manifest.json`

| 策略 | 本次使用的 checkpoint |
| --- | --- |
| XORSGAT / OURS | `XORSGAT_best_ep880.pt`，Best880，不能误用旧 Best800 |
| gat-mappo | `gat-mappo_latest_ep1500.pt` |
| handcrafted(4prior) | `handcrafted_4prior_latest_ep1500.pt` |
| MFCSCN | `MFCSCN_best_ep1360.pt` |
| sa-madrl-m | `sa-madrl-m_latest_ep1500.pt` |
| gat-d3qn-original | `gat-d3qn-original_latest_ep1500.pt` |
| Static | 无模型文件，StaticPolicy |
| Greedy-gap | 无模型文件，GreedyGapPolicy；与 Static 是不同策略 |

以上模型文件都在注册表所在目录中。XORSGAT Best880 SHA256：
`ae1bd31787f4fd5aba4af9e2d9b135bb10c9f9c523f4f8bf17cc3682efd7d5a8`。
历史固定场景成功率85.0187%指该 Best880 在历史协议下的结果，不是所有扩展规模的固定成功率。

本轮通用协议：

- 每个模型/变量组合使用100场，固定种子4100–4199，仿真200step，每步5min。
- 相同规模下各模型核验初始物理世界与外生场景哈希配对一致。
- 冻结模型参数、特征归一化参照、TopK及既有仿真/匹配/计价逻辑，不重新训练。
- 学习策略使用合法动作掩码下的 argmax，不按概率采样。
- 默认 EV初始电量均值40kWh、标准差16kWh，低电量阈值10kWh，FCS=5。
- 默认最长可匹配等待20min；离散超时失败检测发生于25min。
- 增加MCS时沿用原来10辆的参考场景，加独立随机数生成的嵌套额外车辆，不消耗仿真外生随机数。

## 3. 等待时间的定义（容易混淆）

`metrics_v2` 的等待时间横坐标表示“最后允许匹配的等待时间”。
失败条件使用 `wait_time_steps > MAX_WAIT_TIME_STEPS`。

| 最长可匹配等待 | 运行时阈值 | 超时检测时间 |
| --- | --- | --- |
| 20min | 4step | 25min |
| 25min | 5step | 30min |
| 30min | 6step | 35min |

旧 `waiting_limit_sensitivity/...delay_30` 命名使用的是失败检测时间30min，
对应最长可匹配等待25min，不能将其当作新补测的30min窗口。
用户要求等待图的横坐标名称保持 `Maximum charging delay(min)`，不要自行改名。
阈值干预仅作用于本进程运行时别名；原配置归一化和单次40kWh充电上限保持冻结。

## 4. 已完成任务与权威结果位置

### 4.1 OURS四组扩展实验

根目录：
`/srv/AI_projects/zyongjay/PPO_v10/extended_results/xor_attention_candidate_supply_demand/metrics_v2`

| 子目录 | 变量组 | 当前组合数 |
| --- | --- | --- |
| `scale` | EV=100,200,…,700 × MCS=10,20,30,40,50 | 35 |
| `electricity` | 电量均值30,35,40,45,50 × 标准差8,10,12,14,16；EV300/MCS10/FCS5 | 25 |
| `waiting` | 可匹配等待5,10,15,20,25,30min × MCS10,20,30,40,50；EV300/FCS5 | 30 |
| `energy_threshold` | 电量均值30,35,40,45,50 × 低电量阈值5,10,15kWh；EV300/MCS10/FCS5 | 15 |

每组包含完整汇总、逐场CSV、修正口径图像与绘图manifest。
共享的原始单元数据在同级 `cells/`。

本窗口补充的等待30min：5组、500场，2026-11-04 13:00:53完成，无错误，
已自动合并到等待组的6个横坐标点，原25组数据未改变。
状态：`waiting/extension_wait30/completed.json`。
原始131组历史总计划仍保留原样；30min扩展有独立计划，不把新5组伪称为历史计划内容。

### 4.2 原模型对比（MCS=10）

目录：`/srv/AI_projects/zyongjay/PPO_v10/extended_results/comparison_among_models`。

- 原图固定MCS=10、FCS=5，EV=100–700，不是MCS=20。
- 父目录当前规范对比组有7款：6款学习模型 + Static。
- 用户先前要求以Static替换Greedy-gap；后来在新规模实验要求两者都保留。
- 父目录8项指标各只有一套规范PNG/SVG，`models_*`重复图名曾清理；不要重新生成重复副本。
- 关键文件：`comparison_data.csv`、`models_combined_summary.csv/json`、
  `models_all_scenarios.csv`、`plots_manifest.json`、`plot_results.py`。
- 被清理重复文件可恢复备份：
  `/srv/AI_projects/zyongjay/PPO_v10/.results_trash/comparison_among_models.e2nXvI/`。
- Static的8项指标后来已补齐，不再只有最初6项。历史Greedy原始数据未删除。

### 4.3 EV700 / MCS40 / FCS5独立模型对比（CPU）

目录：
`/srv/AI_projects/zyongjay/PPO_v10/extended_results/comparison_among_models/ev700_mcs40_fcs5`

- 先完成7款，再独立补Greedy，共8款×100场=800场。
- `models/<策略>/`：所有8款逐场明细、完整汇总与溯源。
- `tables/`、`figures/`：原7款汇总，保留不覆盖。
- `including_greedy/tables/`、`including_greedy/figures/`：含Static和Greedy的8款完整对比，应优先使用。
- `code/`：原7款独立入口；`greedy_supplement/`：Greedy独立入口。
- `_run/`、`_run/greedy_gap/`：计划、日志、源快照和状态。
- 2026-11-04 12:52:24开始，15:34:40完成8款合并，共2小时42分16秒。
- 完成记录：`_run/completed.json`、`_run/greedy_gap/completed.json`；无错误。

### 4.4 EV300/400/500/600补测（GPU）+ EV700参考

目录：
`/srv/AI_projects/zyongjay/PPO_v10/extended_results/comparison_among_models/ev300_700_mcs40_fcs5_gpu`

- 新测试：固定MCS40/FCS5，EV=300,400,500,600，8款×4规模×100场=3200场。
- 复用4.3的EV700/800场，只读引用，完整汇总共4000场。
- 6款学习模型在4090 GPU推理，Static/Greedy和仿真在CPU；没有静默CPU回退。
- EV700仍是此前CPU测试，CSV/manifest明确记录设备与 `reused_reference`。
  不应将700EV描述为本次GPU重测。CPU/CUDA浮点差异可能影响近似并列的argmax。
- CUDA预检查覆盖32组；600EV每款完整200step，其余8step；场景哈希配对通过。
- 最大预检查预留显存608MiB，允许4进程并行。
- 2026-11-04 15:58:52开始，17:16:26全部完成，耗时1小时17分34秒。
- 32组全部100场，无错误，8项指标折线图已生成，原700EV记录未修改。
- 目录：`models/<策略>/ev<N>/`、`tables/`、`figures/`、`code/`、`_run/`。
- 首选数据：`tables/comparison_data.csv`、`tables/all_scenarios.csv`。
- 首选状态：`_run/completed.json`、`results_manifest.json`。
- 查询到对应服务正常退出（inactive/dead，退出码0）。GPU空闲是当时观测，若需新任务应重新查询资源。

成功率核验表（%，逐场成功率等权平均）：

| 策略 | EV300 | EV400 | EV500 | EV600 | EV700 |
| --- | ---: | ---: | ---: | ---: | ---: |
| XORSGAT | 96.1297 | 96.3406 | 95.5937 | 93.5868 | 91.2360 |
| gat-mappo | 94.2607 | 94.2997 | 93.9619 | 92.5013 | 89.8274 |
| handcrafted(4prior) | 96.5709 | 96.3329 | 94.9988 | 92.5454 | 90.0606 |
| Static | 91.4630 | 89.2126 | 86.4895 | 83.7128 | 80.4105 |
| MFCSCN | 89.8702 | 89.0531 | 87.3208 | 85.3387 | 83.9229 |
| sa-madrl-m | 92.7634 | 92.8944 | 92.0140 | 90.8029 | 89.0698 |
| gat-d3qn-original | 85.4574 | 85.9916 | 86.4988 | 85.7443 | 84.0679 |
| Greedy-gap | 83.1054 | 83.8131 | 83.3022 | 82.4793 | 81.1877 |

该表只是MCS40/FCS5协议，不与历史85%成功率直接混为同一难度的结果。

## 5. 指标定义和新旧绕行距离（重点）

8项业务指标：

1. EV成功率：success/(success+fail)，不把全程未请求等未解决车辆直接算失败。
2. FCS+MCS对EV总体净收益；MCS/FCS分项保留，FCS对MCS补电内部收入不混入EV收益。
3. EV平均匹配等待时间，使用成功匹配与失败EV的等待步数×5min，不包含额外行驶/充电预估时间。
4. EV平均充电绕行距离，当前主图为修正后的实际位置口径。
5. MCS平均空闲时间。
6. FCS平均空闲时间。
7. MCS移动成本：原始 `mcs_cost` 是全车队总移动电能费用，不含补电购电等全成本；
   绘图已按MCS数量归一化为 `avg_mcs_movement_cost`，不要再次除以数量。
8. 每辆MCS对EV的平均充电销售收入；模型对比8图包含，OURS电量分布额外绘制。

### 修正后的绕行距离

匹配时采集：
`d(实际EV位置,充电点) + d(充电点,下一路点) - d(实际EV位置,下一路点)`。

- 每场分母为成功匹配的EV（MCS+FCS，包括reset阶段匹配）；此处沿用代码 `is_charged` 统计口径，
  不应擅自改成“已物理完成充电”的另一种定义。
- 每场平均后，再对100场等权平均。
- 字段：`avg_ev_detour_distance_km`、`total_ev_detour_distance_km`、`detour_ev_count`。
- 总体、MCS/FCS分项实际绕行总距离和数量均有保存。
- 当前GPU扩展主图 `figures/ev_detour_distance_vs_evs.png` 是该修正口径，已核对文件哈希与绘图manifest。

### 旧口径

- 原匹配逻辑传入的 `detour_dist_km` 在统计旁路中保留。
- 每场保存：`legacy_ev_detour_total_km`、`legacy_detour_negative_count`、
  `legacy_detour_negative_total_km`。不是完整逐EV轨迹导出。
- 旧平均可精确重建为：每场 `legacy_ev_detour_total_km / detour_ev_count`，再对100场等权平均。
- 不可使用“所有场总距离/所有场总匹配数”冒充场景等权均值；不能对负数取绝对值或截零。
- 旧量可能因初始化/reset位置与保留轨迹索引不一致而有负数或正向偏差；没有负数也不保证正确。
- **只修正了测试统计采集，未修复/改变历史仿真的匹配、充电量、计价或其他状态转移。**
  若将来修复仿真本身，需要视为另一个实验协议，不能悄悄混合旧结果。

采集入口：
`/srv/AI_projects/zyongjay/PPO_v10/extended_results/evaluation_v2/worker.py`、`detour.py`。
后者包装原 `EV.set_target`，原参数全部不变，新几何只另存旁路字段。

## 6. 新增旧口径图的目录与最终状态

### 6.1 OURS四组旧口径图

根目录：
`/srv/AI_projects/zyongjay/PPO_v10/extended_results/xor_attention_candidate_supply_demand/metrics_v2/legacy_detour`

- `scale/`：35组合；`electricity/`：25组合；`waiting/`：30组合（含30min）；
  `energy_threshold/`：15组合。
- 用户最终要求4组全部使用折线图，均已完成；电量分布旧图不再用分组柱状图。
- 各组有 `summary.csv`、`scenarios.csv`、`manifest.json`，PNG/SVG名称带 `_legacy`。
- 新旧口径图分开存放，原主目录中的新口径图、CSV、manifest哈希均保持原样。
- 脚本：此根目录下 `plot_results.py`，仅重绘4组旧口径图，不仿真。

### 6.2 OURS额外三维图

同根目录 `plot_surfaces.py`，两组输出：

- `electricity/ev_detour_distance_vs_mean_electricity_3d_legacy.png` / `.svg`。
- `scale/ev_detour_distance_vs_evs_3d_legacy.png` / `.svg`。
- 两组各有 `surface_points_legacy.csv` 与 `surface_3d_manifest.json`。
- 曲面只使用已测25/35点的旧口径均值；细网格双线性插值仅用于显示，没有伪造测试点或外推。
- 配色：低值紫色→蓝→青→绿→黄→高值红色，白背景。
- 用户反复调整过角度/坐标轴，**最后明确要求恢复“原始上升坡面朝屏幕”**。
  不要恢复中途的“强制低值角点处于前下中央”版本。
- **最终配置**：elevation=28°；electricity azimuth=45°；scale azimuth=-135°。
  X轴按数值递增，Y轴反向：electricity X=[30,50],Y=[16,8]；scale X=[100,700],Y=[50,10]。
- PNG、SVG均已恢复上述配置，原始数值、旧折线图没有改变。

### 6.3 八模型EV300–700旧口径折线图

目录：
`/srv/AI_projects/zyongjay/PPO_v10/extended_results/comparison_among_models/ev300_700_mcs40_fcs5_gpu/legacy_detour`

- 最新已生成：`figures/ev_detour_distance_vs_evs_legacy.png` / `.svg`。
- 数据：`tables/ev_scale_summary.csv`（40行）、`tables/ev_scale_scenarios.csv`（4000行）。
- 溯源：`ev_scale_manifest.json`；8策略、EV300/400/500/600/700，固定MCS40/FCS5，
  每组合100个有效场景；包括EV700原CPU参考。
- 同目录还保留先前生成的EV700旧口径柱状对照图与其数据，不是另一次仿真。
- 已验证旧图不修改GPU主目录中的修正口径图像。
- 脚本：`render.py`。全测试已完成；`--wait-for-sweep`现在会直接出完整旧折线图，
  不是需要继续运行的后台监测任务。

## 7. 代码入口与运维边界

共享测试代码：
`/srv/AI_projects/zyongjay/PPO_v10/extended_results/evaluation_v2/`

- `protocol.py`：冻结模型注册、参数组合、100种子、指标和哈希。
- `loaders.py`：严格权重载入、进程内尺度适配和运行时阈值干预。
- `worker.py`、`detour.py`：统一统计、逐场append、错误隔离/重试、完成检查。
- `plot.py`：四组主图；models组委派父目录规范绘图，避免重复文件名。
- `waiting30_supplement.py`、`launch_waiting30_supplement.py`：本轮等待30min补测，已完成。
- `test_recovery.py`：场景/单元失败不丢其他结果、续跑去重、旧部分结果归档等回归测试。

GPU扩展 `code/experiment.py` 是独立包装，不改训练模型主体：
先在CPU严格载入，再把actor/online和buffers放到CUDA，Agent.device同步CUDA；TF32关闭。
运行时manifest与逐场数据标记设备；每10个场景清一次CUDA缓存；各单元独立子进程。
规则策略保持CPU；GPU前端改变时禁止无声明续接已有相同目录。

已完成的用户级systemd服务（仅供核验历史，不要重新启动）：

- `ppo-xor-wait30-20261104-124540.service`
- `ppo-compare-ev700-mcs40-20261104-125224.service`
- `ppo-greedy-ev700-mcs40-20261104-125622.service`
- `ppo-compare-gpu-mcs40-20261104-155852.service`

沙箱内 `nvidia-smi` 可能报无法连接驱动；宿主权限的只读查询确认过4090可用。
如需新GPU工作，应按当前权限重新只读检查，不能凭旧空闲信息启动。
不要以进程名批量杀Python，不操作其他用户/任务进程。

## 8. 新主对话如何接续

当前没有未完成的测试、绘图或自动跟进目标。本文件只负责移交状态。
建议新主对话先读本文及相关当前manifest，确认工作区和目录，再等待用户下一步安排。
不需要重新仿真、重训、重绘或清理，也不要把交接文档中的历史步骤当作新授权。

用户可在新主对话发送：

> 请读取 `/srv/AI_projects/zyongjay/PPO_v10/docs/side_conversation_handoff_20261104.md`，
> 接续此前次对话的扩展实验与绘图工作。先确认你已理解当前状态和结果目录；
> 暂不启动训练、测试或其他任务，等我后续指示。
