# XOR-Attention withprior / λ=0

在MCS、FCS、EV三类原始节点中，正常计算四项邻域统计：quasi数、IEV数、
可用MCS数、可用FCS槽位数。使用原生二值图邻域统计及log1p归一化，不做屏蔽，
MCS18/FCS10/EV13维输入及真实图边不变。

与noprior_ppo_only版本相比，只切换这四项统计的启用状态；相同两层XOR路由、
每通道32维、单头点积注意力、Actor/Critic和local_outcome_v1 reward。
success_coef=0、edge_coef=0、auxiliary_objective=none；直接复用原po_rollout/po_ppo，
不生成辅助标签、校准或辅助损失。保留dropout/TF32/图诊断关闭、共享图存储、追加日志、
每10次update清理CUDA缓存及相同六幅曲线。

默认从头1500轮，seed42、200步、8轮/update、5epochs、batch512/micro128，
LR3e-4/5e-4、gamma.99、GAE.95、clip.2、entropy.01、grad clip.5。
验证4000–4015、每80轮；测试4100–4199保留，不用于训练或选优。选优规则不变。

历史results/formal已经是启用统计的λ=0训练；本次按用户要求独立重训，
不覆盖该历史记录，也不复用旧模型或短验收的参数。相同seed的重复训练不是新的独立种子实验。

代码入口：withprior_ppo_only/train.py。
结果：experiments/xor-attention/results/withprior_ppo_only/，checkpoint在其checkpoints/，
曲线convergence_curves.png；训练/验证日志、配置和源码快照同目录。
独立版本xor_attention_withprior_ppo_only_v1，checkpoint保留原生含统计特征schema。

```bash
.venv/bin/python -m unittest discover -s experiments/xor-attention/withprior_ppo_only -p test_variant.py -v
.venv/bin/python experiments/xor-attention/withprior_ppo_only/train.py --device cuda
```

正式训练以systemd用户服务启动，关闭会话后继续运行；服务运行时不要重复执行前台命令。

正式服务：`ppo-xor-attention-withprior-ppo-only-1500-20261028.service`。
日志：`experiments/xor-attention/results/withprior_ppo_only.stdout.log`。
