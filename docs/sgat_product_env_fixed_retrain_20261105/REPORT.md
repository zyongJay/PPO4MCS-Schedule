# 乘法SGAT：修复环境中的独立重训练

启动时间：2026-11-05T21:36:52.522278+08:00（Asia/Shanghai）。模型为product_attention_candidate_cross_channel，入口experiments.candidate_cross_channel_v1.product_attention.train；后台服务ppo-sgat-product-env-fixed-20261105-213505.service，PID1775619。

## 模型与环境

与本次修复环境XORSGAT使用相同cross-channel交互读出、四项原始邻域统计、五维Actor上下文、local_outcome_v1奖励和PPO-only训练。
Actor与Critic第二层采用符号乘法路由：正边保持B/U，负边交换B/U；第一层及其他网络模块沿用原实现。Actor65221参数、Critic82721参数。

实际训练和验证入口：product_attention.train → xor-attention.train（绑定乘法Agent及配置）→ xa_rollout/po_rollout.collect → lo_env.Engine → demo.World.init_world。
每场创建新World，保留首次生成且通过需求筛选的电量，未再次reset或采样。共享reset本身也已修复为自身轨迹起点+首次缓存电量。

## 与历史及XORSGAT训练对齐

从头训练1500轮、seed42、每场200步；训练seed42–1541，验证seed4000–4015共16场，预留测试seed4100–4199。
每8场更新、5epochs、minibatch512、microbatch128；Actor学习率0.0003、Critic0.0005、entropy0.01；初始及每80轮验证，周期checkpoint每40轮，latest每次更新保存。设备RTX4090/CUDA，Torch单线程。

全部超参数、聚合配置和读出均与历史乘法SGAT一致。与修复环境XORSGAT的超参数对齐；同seed新初始化Actor/Critic张量与历史SGAT和修复环境XORSGAT的initial_model逐项相同。比较只用于核查，不向本次训练加载这些checkpoint或优化器。

历史源码差异仅5处环境修复及测试：demo/core.py、demo/environment.py、demo/world.py、lo_env.py、test_local.py；新增test_verify_world_reset.py。模型、乘法路由、PPO、奖励、matching和轨迹数据指纹均未改变。environment_vs_original.patch保留本次环境差异。

## 启动前验证

- 3个seed（42、4100、4199）的实际collector环境检查：300EV全部轨迹及首次电量一致，额外reset为0。
- 7项测试通过：参数/RNG/优化器引用对齐，乘法四条路径、Q/K/V路由、首层保持/次层改变、PPO真实更新与replay、200步训练/推理一致、原生保存/加载/续训和版本隔离。
- 历史指纹不变的旧测试假设由明确5文件环境增量核查替代；未修改历史指纹或旧结果。
- 原生训练已写出的config.json与本次audit的配置、源码指纹和乘法聚合完全一致，确认使用CUDA。

## 独立输出

结果目录：/srv/AI_projects/zyongjay/PPO_v10/experiments/candidate_cross_channel_v1/results/product_attention/env_fixed_retrain_20261105_213505

保存config.json、source_snapshot、training_log.csv、updates.csv、validation.csv、validation_scenarios.csv、业务/奖励事件、convergence_curves.png及全部checkpoint。
stdout.log链接本次训练日志；run_audit链接本次核查目录。历史SGAT与XORSGAT结果不覆盖。

独立后台服务不随终端或对话关闭而终止，不自动重启；此次只启动训练，没有自动安排固定100场测试。后续固定场景评测沿用用户指定的8项指标口径。

```bash
cd /srv/AI_projects/zyongjay/PPO_v10
.venv/bin/python -B docs/sgat_product_env_fixed_retrain_20261105/status.py
systemctl --user status ppo-sgat-product-env-fixed-20261105-213505.service
tail -n 20 /srv/AI_projects/zyongjay/PPO_v10/docs/sgat_product_env_fixed_retrain_20261105/train.stdout.log
```
