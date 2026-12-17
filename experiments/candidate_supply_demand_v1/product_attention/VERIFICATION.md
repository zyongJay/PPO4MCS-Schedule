# 2026-11-01 正式训练前审查

## 对照边界

- 仅第二层路由从XOR切换为符号乘法；Actor和Critic同时切换。
- 第一层不变；独立W_B/W_U、Q/K及原32维values全部复用，不引入新参数或随机初始化。
- B读取正B/负U/自身B；U读取正U/负B/自身U。
- Q由目标输出通道产生，K和V均读取路由规定的源通道。
- 新候选条件化读出、5维上下文、四项统计、18/10/13原始节点、拓扑及符号不变。
- local_outcome_v1、PPO-only(λ=0)、数值重放复核、训练加速及显存管理不变。
- 默认fresh1500episode/seed42，8episode/update，5epochs，512/128batch，200steps。
  每80轮4000..4015验证16场景，40轮checkpoint；训练/验证排除4100..4199及6000..6199。
- 输出仅results/product_attention/，无自动固定场景测试或持续跟进。

## 静态与CPU验证

compileall通过；乘法版本7项测试通过13.480秒。
与原XOR9项和数值复核3项联合回归19项全部通过29.805秒。

- 对照默认配置除模型标签和routing_rule外逐项一致。
- 对应初始化state_dict所有张量、顺序及构造后的Torch RNG逐项一致。
- Actor48645、Critic82721参数不变；优化器Parameter引用和遍历顺序保持一致。
- 实际图第一层B/U输出严格相同；第二层输出确实变化。
- 四种两跳路径：++/--进入B，+-/-+进入U；关闭self贡献的3节点数值测试通过。
- 非零Q/K下四条路由的Q/K/V来源及W_B/W_U拼接顺序核对通过。
- 不同场景batch隔离、实际PPO梯度更新、辅助标签/损失为0、reward账本对齐通过。
- 200完整step训练/无reward评估的5维上下文、观测、动作与物理状态一致。
- 实际入口保存、严格加载、原生推理、优化器恢复及续训、错误版本拒绝通过。
- 原XOR196个训练源码指纹完全未变；新增控制组冻结203个源码文件。

## GPU短程验收

临时目录：`/tmp/candidate-product-readout-gpu-EcPYWZ/run`。
与正式相同200step、8episode/update、5epochs、512/128batch；仅eval_count临时设1。

- 8episode/9815 Low样本，第1次真实PPO更新及最终保存完成。
- 更新前logprob最大误差4.76837158203125e-7。
- 峰值allocated759.6015625MiB，reserved796MiB（短测，并非正式全程上限）。
- PPO=-0.0021167825，entropy=1.4719186129，total=-0.0168359684；辅助loss/样本数均0。
- GPU计算资源共享时PPO约59.87秒、rollout每轮均值约16.00秒；不作独占GPU速度承诺。
- 正式训练重新seed42初始化，不复用任何短测参数或Adam状态。

GPU检查时另有任务使用约6.3GiB且计算负载高，可用显存仍约18GiB；
只启动本实验新进程，不停止、调参或以其他方式操作已有任务。
