# XORSGAT（OURS）环境修复后的独立重训练

启动时间：2026-11-05 15:06:27 +08:00。后台服务：`ppo-xorsgat-env-fixed-20261105-150431.service`。

## 对比对象与训练调用链

对比清单：extended_results/compared_models_checkpoints/manifest.json中XORSGAT，actual_policy=xor_attention_candidate_cross_channel，旧Best880 SHA256为ae1bd31787f4fd5aba4af9e2d9b135bb10c9f9c523f4f8bf17cc3682efd7d5a8。

实际入口为experiments/candidate_cross_channel_v1/train.py。它复用candidate_supply_demand_v1的base（experiments/xor-attention/train.py），在进程内绑定本模型的Config、runtime.Agent、PPO update及readout配置。训练和每80轮验证均由xa_rollout导出的po_rollout.collect采集；每个collect新建lo_env.Engine与共享demo.World，执行init_world后直接初始匹配/构建观测，未调用二次reset。

原生独立推理则经nodeonly.InferenceEngine→RuleEngine调用reset_world；现在reset恢复首次筛选电量及自身轨迹起点。200步实际训练/推理一致性测试已通过。

## 已核实的修复与可比性

- init_world首次正态分布采样并筛选需要充电的EV；reset按EV id恢复首次电量，不重读CSV、不重新采样。
- EV轨迹、终点、总里程保留，位置恢复自身track[0]，不存在原来的原始CSV行序/筛选EV序列错配。
- reset等待/失败状态与首次场景一致，清除抵达标志、绕行统计。
- matching绕行公式未修改；不以本次训练同时引入其他物理公式变化。
- MFCSCN独立物理副本也已修复，但OURS实际训练不导入该副本。
- 当前全部超参数、模型聚合/readout、奖励和数据SHA256与原XORSGAT训练一致；Actor65221参数、Critic82721参数。同seed42新初始化权重与旧initial_model.pt逐项完全相等。
- 原配置已有源码中，仅demo/core.py、demo/environment.py、demo/world.py、lo_env.py、test_local.py的指纹变化；新增test_verify_world_reset.py。实际增量见environment_vs_original.patch；模型、PPO、奖励和matching源码指纹未变。

## 训练设置与输出

从头训练，不加载旧Best880或Latest1500，不续训旧优化器。

| 项目 | 设置 |
| --- | --- |
| 训练轮数/每场步数 | 1500 / 200 |
| 训练seed | 42–1541 |
| 验证seed | 4000–4015，共16场，初始及每80轮验证 |
| 预留测试seed | 4100–4199，不参与训练、选模 |
| 更新 | 每8场一次，5epochs，minibatch512，microbatch128 |
| 学习率 | Actor0.0003，Critic0.0005 |
| entropy / 辅助项 | 0.01 / 无 |
| 保存 | latest每次更新；周期checkpoint每40轮；best按原验证规则 |
| 设备 | NVIDIA GeForce RTX4090，CUDA，torch_threads=1 |

独立结果目录：/srv/AI_projects/zyongjay/PPO_v10/experiments/candidate_cross_channel_v1/results/xor_attention/env_fixed_retrain_20261105_150431

结果包含config.json、source_snapshot、training_log.csv、updates.csv、validation.csv、validation_scenarios.csv、convergence_curves.png、业务/奖励事件及checkpoints。stdout.log链接至本次控制日志，run_audit链接至本核查目录。原实验结果和对比清单中的权重保持原样。

本次只启动这一个修复环境训练；没有额外启动旧环境对照训练，未自动安排固定100场正式评测。完成后可在修复后的4100–4199场景中对旧、新权重做配对评测；当前启动状态和早期训练指标不能当成最终性能结论。

## 启动前检查

- reset_preflight：6项通过，覆盖原demo/OURS入口、其余6类入口×3seed、直接reset后轨迹/首次电量恢复、禁用重新采样/CSV读取探针。
- model_preflight：4项通过，覆盖模型初始化、PPO真实更新和replay、200步训练/原生推理一致性、checkpoint保存/加载及续训。
- 历史源码完全不变的旧测试假设不适用于此次有意修改环境；audit.py采用明确的5文件增量核查，并保留真实旧指纹及源文件差异，没有改写历史配置。
- audit.json和启动后的原生config.json/source_snapshot一致。

## 查看状态

```bash
cd /srv/AI_projects/zyongjay/PPO_v10
.venv/bin/python -B docs/xorsgat_env_fixed_retrain_20261105/status.py
systemctl --user status ppo-xorsgat-env-fixed-20261105-150431.service
tail -n 20 /srv/AI_projects/zyongjay/PPO_v10/docs/xorsgat_env_fixed_retrain_20261105/train.stdout.log
```

launch.json记录真实PID、命令、GPU状态和来源指纹。status.json记录最近一次主动检查的进度；实时状态以服务和训练CSV为准。该服务独立于终端及对话生命周期，未设置自动重启，失败会保留日志及已有checkpoint。

## 启动验收记录

截至2026-11-05T15:10:06.220381+08:00，已写入24轮训练、3次PPO更新，latest checkpoint存在，服务PID1319397在首批更新后仍active/running。
实际训练生成的initial_model.pt与旧实验initial_model.pt的Actor、Critic权重逐项完全相同；latest checkpoint的模型配置与源码指纹已核对。reward与margin对账通过，训练日志中的核心损失和指标均为有限值。
