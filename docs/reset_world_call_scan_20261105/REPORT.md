# reset_world 全库调用扫描（2026-11-05）

## 结论

仍有其他入口调用 reset_world。之前的取消二次采样，仅适用于 demo/environment.py 的 MultiAgentEnv.reset 和 experiments/local_outcome_v1/lo_env.py 的 Engine.__init__；不能推广为整个 PPO_v10 均已取消。

非快照源码中共13处实际调用：5处运行入口、4处扩展评测包装调用、4处测试/诊断调用。另有399处调用位于冻结源码、历史副本或修复前备份中，完整清单见 inventory.json。包装调用与底层入口属于同一调用链时不能按独立场景重复计数。

## 5处运行入口

| 位置 | 调用链与用途 | 当前影响 |
| --- | --- | --- |
| demo/centralized_env.py:116 | CentralizedDispatchEnv.reset；train_centralized.py:125/248及相关随机测试/可视化入口调用 | 使用修复后的 demo.World，位置按自身track恢复，但仍二次采样电量 |
| demo/collect_v15_xorsgcn.py:37 | XorSGCNEnv.reset；collect_episode:111调用；OptimizedXorSGCNEnv继承；train_v15_xorsgcn.py/trainer_v15_xorsgcn.py及evaluate_node_features_v15.py使用 | 同上；不等同于demo/environment.py的训练流 |
| experiments/baselines/common/environment.py:90 | RuleEngine.__init__；公共规则评测和多个模型推理的共同父类，含OURS原生独立推理 | 使用修复后的共享World，仍二次采样 |
| experiments/baselines/nodeonly/environment.py:20 | NodeTrainingEngine.__init__自行创建World；handcrafted、gat_d3qn、sa_madrl_m、sa_madrl_m_optimized等训练类继承 | 覆盖父类构造函数，因此lo_env.Engine的注释不影响此处；仍二次采样 |
| experiments/baselines/mfcscn/environment/engine.py:51 | create_world→Environment.__init__:63；导入.physics.world.World | 独立副本仍保留旧CSV行分配，轨迹错配和二次采样均未修复 |

## OURS原生独立推理链

experiments/candidate_cross_channel_v1/inference.py:4-6 导入 candidate_supply_demand_v1.InferenceEngine；后者在:52继承nodeonly.InferenceEngine，:55调用父类；nodeonly/inference.py:44-46继承并调用RuleEngine；最终执行common/environment.py:90。

因此，“当前OURS训练无二次采样”成立，“OURS所有推理/扩展评测均无二次采样”不成立。例：electricity_distribution_sensitivity/evaluate.py:65使用原生InferenceEngine；evaluation_v2/loaders.py:42也返回原生推理引擎。

此前reset_fixed_checkpoint_probe_20261105/evaluate.py使用当前lo_env.Engine进行专门诊断，其无二次采样结论不受此扫描推翻；其中analysis_environment_changes/compare.py:105则是刻意保留采样的B组控制。

## 4处扩展评测包装调用

- extended_results/evaluation_v2/loaders.py:138：PairedInterventionWorld.reset_world通过super调用；调整reset时的电量分布并记录初始统计。
- extended_results/rule_baselines/paired_world.py:37：PairedWorld.reset_world通过super调用；生成参考10个MCS后恢复额外MCS。
- extended_results/xor_attention_candidate_cross_channel/electricity_distribution_sensitivity/world_adapter.py:22：EnergyWorld.reset_world通过super调用；均值/标准差敏感性实验专门在reset时改变电量参数。
- extended_results/xor_attention_candidate_cross_channel/mcs_extension/paired_world.py:52：PairedWorld.reset_world通过super调用；参考场景加额外MCS。

这些包装器安装后，公共RuleEngine的reset调用会进入包装器，再进入共享World.reset_world。不能直接删去公共调用而不适配这些实验，否则reset中设置的变量/统计也不会生效。

## 4处测试与诊断调用

- demo/test_verify_world_reset.py:118、133：验证直接reset轨迹一致性及重复reset。
- docs/reset_track_audit_20261105/reproduce.py:83：旧问题复现脚本，原有断言面向修复前源码。
- extended_results/xor_attention_candidate_cross_channel/reset_fixed_checkpoint_probe_20261105/analysis_environment_changes/compare.py:105：有意保留二次采样的对照组。

## 已停用的2处调用

- demo/environment.py:28：注释行，不是可执行调用。
- experiments/local_outcome_v1/lo_env.py:72：注释行，不是可执行调用。

## 统计口径与限制

以工作区实体文件为准；搜索包含git忽略文件及冻结快照，排除.git、__pycache__、.venv；不跟随旧目录兼容符号链接，避免重复计数。Python AST用于剔除注释、定义、mock字符串，只把真正调用表达式计入调用点。所有匹配Python文件均成功解析。另行搜索所有文本格式，命中文件仅有.py、.md、.json、.log及修复补丁.patch，未发现其他格式的可执行调用入口。未发现reset_world的别名赋值或基于getattr的调用写法。

current_files=17、frozen_files=485指最初搜索含reset_world文本的Python文件数，不是调用数量；后续补充的本报告及清单不计入该轮扫描。冻结副本399处调用属于独立统计，使用快照脚本时仍可能执行原始逻辑；不能将其当作当前共享源码已修复。

本次只进行静态扫描和调用链核查，未修改运行源码，未启动训练/批量评测。inventory.json保存扫描位置、定义、分类及当前调用文件的SHA256；current_call_sites.csv提供非快照调用清单。
