# XOR-Attention noprior，λ=0 / PPO-only

与noprior Geometry、Utility版本相同的两层单头点积注意力、XOR路由、32+32维输出、
Actor/Critic及local_outcome_v1 reward。三类节点的四项邻域统计固定为零，其他特征和图边不变。
仅移除辅助监督：auxiliary_objective=none，success_coef=0，edge_coef=0。

直接复用冻结的根训练入口train.py及xa_rollout/xa_ppo（即po_rollout/po_ppo），
不生成Utility、候选排序、几何标签或几何校准；无额外模拟、辅助前向或辅助梯度。
runtime仅复用noprior_utility.runtime中的特征屏蔽；不调用Utility训练或loss。
独立版本xor_attention_noprior_ppo_only_v1，checkpoint校验特征屏蔽schema和版本。

默认seed42、1500轮、200步；每8轮update、5 epochs、batch512/micro128；
LR3e-4/5e-4、gamma.99、GAE.95、clip.2、entropy.01、grad clip.5；
与两款noprior辅助版本一致。训练42–1541，验证4000–4015，测试4100–4199不参与训练/选优。
沿用每80轮验证及成功率容差0.1个百分点后的净收益选优。

训练入口只在当前进程上下文临时绑定Agent、Config及特征屏蔽，不修改历史源码或结果。
沿用共享全局图存储、关闭dropout/TF32/图诊断、追加日志、每10次update清理CUDA缓存，
以及原六幅训练曲线和更新频率。

```bash
.venv/bin/python -m unittest discover -s experiments/xor-attention/noprior_ppo_only -p test_variant.py -v
.venv/bin/python experiments/xor-attention/noprior_ppo_only/train.py --device cuda
```

结果：experiments/xor-attention/results/noprior_ppo_only/

- checkpoints/：initial、best、latest及每40轮checkpoint。
- convergence_curves.png：六幅曲线。
- training_log.csv、updates.csv、validation.csv、business_events.jsonl、credit_events.jsonl。
- config.json、source_snapshot/：配置、数据及源码指纹。

正式训练从头开始；短验证写入临时目录，不复用其权重。正式启动采用systemd用户服务，
关闭会话不影响运行。此README中的命令为前台命令，后台服务运行期间不要重复启动。
