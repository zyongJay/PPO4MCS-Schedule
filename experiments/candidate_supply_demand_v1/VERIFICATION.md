# 2026-10-29 首轮正式训练前验收

本轮仅启动XOR-Attention＋候选条件化需求/替代供给读出。
未实现/启动乘法和无符号新读出控制组；不改动历史源码和实验结果。

## 结构与科学性边界

- 原始MCS18/FCS10/EV13维、四项统计全开、两层点积注意力和XOR路由不变。
- Actor图编码器和Critic初始化与历史withprior同seed控制组逐张量相同。
- Critic保持原结构82721参数；新Actor48645参数（旧Actor21668）。
- 第一层上下文B/U各32维，第二层本车/候选B/U各32维。
- 分通道需求与替代供给摘要各32维；最终266→64→32→1，Stay同评分网络。
- 新Actor使用原训练上下文全部5维（旧Actor仅使用剩余时间）。新增Actor输入
  利用方式和上下文读取均属于本次整体读出改造，不能单独归因于XOR路由。
- 拓扑只作结构相关度证据，不把通信边称为可行服务边；不把归一化供给摘要
  称为可分配容量/成功概率。FCS只出现一次，保留3槽释放时间等原始信息。
- local_outcome_v1及权重不变；PPO-only；无辅助标签、loss和额外匹配/仿真回放。

## 静态和CPU检查

`python -m compileall -q experiments/candidate_supply_demand_v1`通过。

`python -m unittest experiments.candidate_supply_demand_v1.test_readout -v`
9项测试全部通过，14.728秒：

1. 配置/reward相同、编码器与Critic初始化逐数值相同、无Dropout及非法配置拒绝。
2. 新暴露的第二层输出与原编码器相同；四种两跳路径符合XOR真值表。
3. 真实共享需求集合、排除本车、空集零摘要且无NaN/梯度污染。
4. 候选排列等变、不同场景混合batch隔离。
5. EV节点顺序和候选索引同步置换，评分不变（正常浮点容差）。
6. 实际PPO回放、两通道读出与编码器梯度、reward账本对齐、辅助项全零。
7. 合并距离计算及共享Key/Value复用前后，值保持一致（正常浮点容差）。
8. 完整200步训练/无reward评估，5维上下文、观测、动作及物理状态一致。
9. 原生入口保存、严格权重加载、优化器恢复、续训及错误版本拒绝。

历史乘法控制组190文件及withprior控制组186文件源码指纹审计均无变化。

## GPU验收与开销

最终优化后的独立短测：`/tmp/candidate-supply-demand-optimized-gpu-iWoeOa/`
`benchmark.json`与`run/`保存明细；不复用其权重或优化器进行正式训练。

- RTX4090，8轮各200步，8轮/update，5epochs，batch512/micro128。
- 仅验收时eval_count=1；正式恢复16个验证场景。
- 9802 Low样本；更新前logprob最大误差2.384185791015625e-7。
- 峰值allocated748.171875MiB，reserved792MiB（短测值，并非全程上限）。
- PPO update15.999秒；每轮rollout均值4.499秒。
- 辅助loss、系数、标签数均为0；PPO=-0.0018130404，entropy=1.4726191802，
  Actor total=-0.0165392319，满足PPO−0.01×entropy。
- 同输入batch128，旧/新Actor前向4.545/6.834ms，前向+反向9.051/13.076ms。
  新/旧约1.504倍和1.445倍；是并发GPU环境下短测，不是整轮加速比承诺。
- 已合并3次重复距离计算为1次，同图不同MCS复用Key/Value。
  优化前后首8轮业务记录及reward一致，正常浮点计算误差仍然存在。

## 正式训练

新初始化，1500episodes，seed42，200step，8episodes/update，5epochs，
batch512/micro128；lr3e-4/5e-4，gamma0.99，GAE0.95，clip0.2，entropy0.01。
每80轮验证16个场景4000..4015；每40轮checkpoint；保留4100..4199测试种子。
追加CSV、紧凑全局图buffer、每10update释放缓存、六图输出保持原入口。

正式目录：`experiments/candidate_supply_demand_v1/results/xor_attention/`。
`launch.py`仅创建本实验的独立user systemd服务，不随Codex窗口关闭退出。
不自动开启固定场景测试，不创建持续目标、自动跟进或监控，不操作其他进程。

## 1176轮后续训验收（2026-10-29）

- 原运行在下一批更新前报错，保存到1176轮/147update，无模型损坏证据。
- 恢复1176checkpoint只读复现1177..1184，共9100 Low样本：不同GPU重放
  调用的误差约1.6e-5..2.3e-5；一次最大2.2888e-5，原rollout分组1.3351e-5。
  无Dropout、参数有限；批量形状和GPU归约的float32差异可复现。
- 新增本实验专用ppo.py，PPO算术未修改。通常仍执行strict2e-5；仅原分组
  严格通过且完整策略分布差异受限时允许小数值漂移（上限1e-4、概率差1e-5、
  KL1e-8）。真正不一致、含Dropout/BatchNorm或超限仍报错。
- 12项CPU测试全部通过，16.726秒：原9项加新旧PPO参数/指标逐张量一致、
  数值分支接受测试、原分组不符/策略分布超限/随机模块/大误差拒绝测试。
- 恢复Adam优化器，在内存中执行第148次GPU更新成功，不写正式模型：
  9100样本，5epochs，更新前误差1.621246337890625e-5，reserved810MiB，
  PPO10.46秒，辅助项全0；正式续训不复用验收后权重。
- 仅原train.py变更和新增ppo.py/resume.py/test_replay_guard.py；模型、Critic、
  reward、共享原PPO源码及其余训练配置源文件指纹未变。
- resume.py先在原目录内备份旧模型/配置和记录新旧源码指纹，再只更新迁移
  checkpoint的源码元数据，保留权重、优化器、RNG和选优记录并独立后台续训。
