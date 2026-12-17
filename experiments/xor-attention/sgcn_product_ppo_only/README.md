# SGCN-Product-Attention / withprior / PPO-only

以最近XOR-Attention withprior、λ=0为控制，只改第二层符号路由。
参考作者论文 https://arxiv.org/pdf/1808.06354 公式3–6。
这是SGCN乘法路由的Attention对照，不是完整复现原SGCN的均值聚合或监督学习损失。

```
符号乘法：++ -> +，+- -> -，-+ -> -，-- -> +。
第一层保持：B1 = SiLU(W_B1 [A+(H0,H0), H0])
            U1 = SiLU(W_U1 [A-(H0,H0), H0])
第二层乘法：B2 = SiLU(W_B2 [A+(B1,B1), A-(B1,U1), B1])
            U2 = SiLU(W_U2 [A+(U1,U1), A-(U1,B1), U1])
原XOR第二层：B2读取正边U1、负边B1；U2读取正边B1、负边U1。
```

A符号(X,Y)沿原符号邻域读取源Y，目标Query由X决定；单头32→16 Q/K缩放点积，
每条目标/符号/路由独立softmax，value保留32维，不添加V。自节点另行拼接，
每层独立W_B/W_U、无新增自环/门控/FFN/dropout；输出[B32,U32]为64维。
复用现有模块初始化并替换路由层，不重新初始化任何参数或消耗额外随机数。
新旧模型每个state_dict参数及初始化后的torch RNG状态应完全一致。

三类节点四项统计正常启用，原始维度18/10/13、实际图边及符号不变。
同local_outcome_v1、auxiliary_objective=none、success_coef=edge_coef=0。
Actor21668、Critic82721参数，Actor/Critic相互独立；解码器和loss均不改。

从头1500轮、seed42、200步、8轮/update、5epochs、batch512/micro128，
LR3e-4/5e-4、gamma.99、GAE.95、clip.2、entropy.01、grad clip.5；
训练42–1541、验证4000–4015、预留测试4100–4199。保持原选优、六幅曲线、
追加日志、共享图、关闭TF32/dropout/图诊断、每10次update清理CUDA缓存。
严格区分模型标识sgcn_product_attention及独立checkpoint版本。

代码：experiments/xor-attention/sgcn_product_ppo_only/。
结果：experiments/xor-attention/results/sgcn_product_ppo_only/。
train.py复用冻结原训练循环，只绑定Agent/Config/路由元数据；不改历史源码和结果。
run_experiment.py先GPU训练1500轮，成功结束后自动CPU测试latest的100固定场景。
评估保持与XOR控制组相同CPU、argmax、200步及baseline九项指标；
只新测乘法模型，复用XOR latest既有测试，核对初始世界哈希并输出配对区间。

```bash
.venv/bin/python -m unittest discover -s experiments/xor-attention/sgcn_product_ppo_only -p test_product.py -v
.venv/bin/python experiments/xor-attention/sgcn_product_ppo_only/run_experiment.py
```

正式启动使用systemd用户服务，关闭会话后继续完成训练/测试，不做实时监测或聊天自动跟进。
服务运行期间不要重复执行前台命令；短验收写临时目录，不复用短验收权重。

后台服务：`ppo-sgcn-product-attention-1500-fixed100-20261029.service`。
日志：`experiments/xor-attention/results/sgcn_product_ppo_only.stdout.log`。
