# 恢复首次通过筛选的EV电量；同步修复MFCSCN（2026-11-05）

## 修改后的语义

共享demo/world.py和MFCSCN独立environment/physics/world.py采用相同处理：

1. init_world仍按原来的正态分布采样，仍保留“电量不足以完成CSV轨迹”的筛选，未改变首次场景的生成规则。
2. 每辆EV通过筛选后，按EV id缓存其首次电量到World._initial_ev_remain_kwh。
3. reset_world不读取/洗牌CSV，不调用正态分布采样；从该EV自身track[0]恢复位置，用缓存的首次电量调用EV.reset，保留轨迹、终点和总里程。
4. 和init_world一样，在EV.reset的初次状态判定后再执行set_charge，使低电量等待计数、极低电量失败标志与首次场景一致。set_charge只判定状态，不生成电量。
5. 两份core.py的EV.reset同步清除is_arrive和detour_dist_km，避免复用World时带入上一场的抵达标志和绕行统计。

初始电量不是CSV中的remain，也不是再次抽取的正态分布值。修改均值/标准差后，应构造新World，才会重新采样并重新筛选；对已有World执行reset不会改变场景的初始电量。

## 为什么保留其他reset调用

未继续注释剩余运行入口。集中式CentralizedDispatchEnv.reset和XorSGCNEnv.reset是复用同一World重新开场的接口，必须清除上一场状态；删除调用后不能正确重开场。公共RuleEngine还被扩展场景包装器使用，包装器通过reset设置额外MCS等状态。NodeTrainingEngine和MFCSCN.create_world虽然当前每场新建World、技术上可省略构造后的reset，但底层修复后该调用已无二次采样或错配问题，无需再改变其生命周期。

此前demo/environment.py与experiments/local_outcome_v1/lo_env.py中注释的调用保持原状；两条流仍每场创建新World。

## 回归与运行验证

- 加强demo/test_verify_world_reset.py；先验证旧源码得到8个失败、0个导入/执行错误，见before_tests.json和before_tests.log。
- 最终6项测试通过，见after_tests.json和after_tests.log。
- 直接reset覆盖共享World和MFCSCN独立World，seeds=42、4100、4199。人为改变位置、电量、track_index、等待计数、抵达标志、绕行距离、世界步数后，确认恢复首次场景，重复reset保持相同结果。
- 用会报错的探针替换np.random.normal及pd.read_csv，确认reset不会重新采样EV电量或读取轨迹数据。构造后修改分布参数为1000/0，reset仍恢复原始筛选电量。
- 6类实际入口（集中式、XorSGCN、RuleEngine、NodeTrainingEngine、OURS原生InferenceEngine、MFCSCN独立Environment）×3个seed=18组：确认reset被调用一次，且EV位置、电量、轨迹、需求与构造结束相同，错配全部0/300。
- 原demo主训练、OURS当前训练及v11-v15适配器的无额外reset检查继续通过。
- 公共ControllerTests与NodeOnly的物理/推理一致性测试共6项通过。其中Static、Random规则和NodeOnly训练/参考、推理/训练分别进行完整200步对比，检查动作、物理状态及相关奖励账本，见entry_parity.log。
- 集中式现有3项smoke不变量通过，见centralized_smoke.log。
- MFCSCN独立物理Environment以Stay动作运行3个seed各200步，每组检查201次匹配入口，未匹配EV轨迹错配均0，奖励及指标有限。
- 集中式和XorSGCN在同一World运行3步再reset，初始电量及轨迹起点恢复；集中式完整EV状态与首次构造相同。见smoke_results.json。

中途跨入口对比定位到低电量等待/失败状态的初始化差异，修复后的结果以上述最终日志为准；before_status_alignment.log保留定位证据。

## 历史实验与扩展脚本边界

没有修改matching中的绕行距离公式，没有训练模型，没有改写已有checkpoint、历史结果或冻结源码快照。旧指纹校验保持原样，旧实验协议仍由其快照/历史结果定义。

特别注意两处旧扩展脚本：

- extended_results/xor_attention_candidate_cross_channel/electricity_distribution_sensitivity/world_adapter.py:17-22
- extended_results/evaluation_v2/loaders.py:136-138

它们仅在reset期间临时修改EV_POWER_MEAN/STD。新reset读取首次电量缓存，因此这种干预方式不再改变电量。不能将这些脚本未经适配的新运行当成有效均值/标准差敏感性实验；需按新实验协议在构造/筛选阶段施加参数，并重新核定场景配对规则。此轮未重新设计或运行这类历史实验。此前analysis_environment_changes/compare.py中通过显式reset保留采样的B组诊断也不再能在新源码下恢复旧采样协议，原有报告应按当时源码理解。

## 文件与复查

before/保留修改前工作区文件，changes.patch为本轮增量，manifest.json记录前后SHA256；保留用户已有的工作区改动。

```bash
cd /srv/AI_projects/zyongjay/PPO_v10
.venv/bin/python -B demo/test_verify_world_reset.py
.venv/bin/python -B -m unittest experiments.baselines.common.test_baselines.ControllerTests experiments.baselines.nodeonly.test_nodeonly.NodeOnlyTests.test_full_horizon_features_physics_and_reward_match experiments.baselines.nodeonly.test_nodeonly.NodeOnlyTests.test_actor_only_inference_physical_parity_without_reward
.venv/bin/python -B demo/test_centralized_smoke.py
.venv/bin/python -B docs/reset_initial_energy_fix_20261105/smoke_check.py
```
