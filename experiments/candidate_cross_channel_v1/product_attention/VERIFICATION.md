# 乘法路由交互版验收：2026-11-02

## 对照边界

- 相对于已完成的candidate_cross_channel_v1 XOR版，仅Actor和Critic第二层
  改为经典符号乘法：正边保持B/U，负边切换B/U，上一层自身分支保留。
- 第一层、四项原始统计、两组交互及其配对/投影/乘积/绝对差、330维评分输入、
  Stay双token、候选mask、供需读出和完整5维上下文均不变。
- Actor65221、Critic82721参数不变；所有初始化张量/参数顺序/外部CPU RNG与
  同seed XOR版逐数值一致，路由替换不初始化模块，不改变优化器参数引用。
- local_outcome_v1、PPO-only、原加速入口/共享图buffer/append日志/
  每10update清理CUDA缓存/六幅曲线/数值回放保护均复用。
- 不修改任何已完成实验源码/checkpoint/结果，不加载已训练XOR权重。
- 新源码指纹210文件，包含原XOR203文件及实际复用的乘法路由内核。

## CPU

- 新乘法交互版12项测试全通过，13.918秒。
- 原XOR交互版12项及数值回放保护3项全通过，17.515秒。
- 总计27项通过，compileall通过。
- 覆盖四种路径真值表、Q/K/V路由及参数引用、初始化/配置对齐、交互梯度、
  Stay/padding、候选排列/EV重编号不变性、场景batch隔离、实际PPO零辅助项、
  完整200步训练/推理动作/观测/上下文/物理状态一致、保存/加载/续训和版本隔离。

## GPU

独立短测目录：`/tmp/cross-channel-product-gpu-B38zFK/run/`。
RTX4090，8episodes×200steps，生产batch512/micro128、5epochs。
仅验收时eval_count=1，正式恢复16个验证场景。

- Low样本9815。
- 更新前log-prob最大误差2.384185791015625e-7；未触发数值回退。
- 辅助loss=0，辅助观测数=0。
- 峰值allocated764.27734375MiB、reserved796MiB（短测，不是全程上限）。
- PPO更新11.422秒。
- 短测源码指纹与正式入口一致；短测权重/优化器不复用。

## 正式训练

默认从头1500episodes/seed42/200steps，其余配置与XOR版一致。
结果：`experiments/candidate_cross_channel_v1/results/product_attention/`。
启动器只创建该实验的独立systemd user服务；关闭Codex不终止训练。
不操作其他进程，不自动测试或创建自动跟进。
