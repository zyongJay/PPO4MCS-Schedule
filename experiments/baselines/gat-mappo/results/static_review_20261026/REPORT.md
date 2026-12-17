# GAT-MAPPO与XORSGCN静态复核（2026-10-26）

结论：MAPPO主体、输入口径（noprior）及reward一致，但与已训练的XORSGCN noprior＋几何辅助lambda0.01相比，不是严格只有图模块变化。GAT-MAPPO额外关闭了几何辅助loss。

本次仅读取AST、源文件及配置，没有修改模型或配置，没有运行训练、仿真或测试。

| 项目 | GAT-MAPPO | XORSGCN noprior |
|---|---|---|
| 图编码器 | gat_d3qn同款无符号两层64维GAT | XOR路由＋正负通道32＋32维 |
| Actor非图任务头 | 相同65→32 / 64→32距离打分、关系偏置、Stay分支 | 同左 |
| Critic非图任务头 | 相同候选编码与池化，217维输入，包含global_state20/context5 | 同左 |
| Actor/Critic参数与优化器 | 相互独立、Actor跨MCS共享，Adam | 同左 |
| 原始观测 | MCS18/FCS10/EV13，四项统计均置零 | 同左 |
| 合法动作与TopK | Stay＋最多9个安全quasi | 同左 |
| local outcome reward v1 | 相同账本、执行器、13项系数和延迟归属 | 同左 |
| PPO/GAE | 相同clip与entropy项、value MSE、Serve内GAE及终止边界 | 同左 |
| Actor / Critic学习率 | 0.0003 / 0.0005 | 同左 |
| gamma / GAE lambda | 0.99 / 0.95 | 同左 |
| 每批场景 / PPO epochs | 8 / 5 | 同左 |
| minibatch / microbatch | 512 / 128 | 同左 |
| clip / entropy / grad clip | 0.2 / 0.01 / 0.5 | 同左 |
| 默认正式训练 / 验证 / 测试 | 1500轮；4000–4015验证；4100–4199测试 | 同左 |
| 几何辅助loss | 关闭，edge_coef=0 | 开启，edge_coef=0.01 |

GAT-MAPPO总Actor损失为L_PPO−0.01H；XORSGCN noprior为L_PPO−0.01H＋0.01L_geometry。几何loss不属于环境reward，但会影响编码器梯度和训练结果。因此严格单变量图模块实验还需统一该项；双方均关闭或双方使用相同定义/系数的辅助监督，才能控制这项变量。

若对照XORSGCN未屏蔽四项统计的results/formal，原始观测还存在一项额外差异。

非图Actor/Critic构造体在排除模块初始化和编码器赋值后AST完全一致，forward及决策逻辑继承同一实现。初始化规则相同不意味着同一seed下所有任务头初始权重逐位相同，因为编码器改变会改变随机数消耗。

正式默认参数取自Config继承关系静态解析，并未将8轮/eval_count2的GPU验收配置误认为正式默认值。

源码核对：XORSGCN noprior187份、GAT-MAPPO验收212份均与快照一致；共有175份源文件，哈希全部相同。详细字段比较见audit.json。
