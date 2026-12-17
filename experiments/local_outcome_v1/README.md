# Local Outcome v1

独立的新局部奖励实验；不覆盖历史 outcome、team_utility 或其他训练结果。
完整约定见 [SPEC.md](SPEC.md)。两款模型共用本目录的奖励、Actor/Critic
任务头、回放、PPO、评估与配置；只选择不同的图编码器。

## 2026-10-18：仅纠正辅助监督

当前 `train.py` 默认 `--auxiliary-objective action_utility_v1`。Actor 的
类、参数、forward、候选评分和图聚合没有修改；reward、固定 High、物理
匹配、Critic/GAE、PPO 超参数和六幅曲线也保持不变。不新增候选条件化
读取，不启用 Lrank，不会自动启动训练或覆盖已有结果。

新目标是同一 Serve 的实际有符号折扣回报（含原账本的成功、失败、经济、
移动、等待和安全项），减去采样时存下的旧 Critic 值，再除固定
`utility_scale=1`。不裁剪到 `[0,1]`，不使用更新后的 Critic 或归一化优势。
以 **Actor 已有的所选合法动作 raw logit** 回归该目标，使用 Huber(delta=1)。
旧 `success_bias`/成功 logit 输出保留以维持参数和 checkpoint 兼容，但不再
用于这个新损失。`success_coef=.1` 为兼容现有 CLI 保留名称，在新模式中
是 utility loss 系数；`success_gamma` 仅在历史模式使用。

完整有限 episode 的未结束 Serve 具有已观察到的有限回报，不再作为
EV 成功/失败标签。若只提交不完整采样片段，开放 Serve 的效用标签屏蔽。
这是已执行动作的行为策略下相对效用估计，不是未选候选的反事实标签，
也不是充电成功概率。只增加与当前 PPO 回报一致的表示监督，不承诺
解决 reward 与全局 KPI 的所有偏差。

日志新增 `utility_target_*`、`utility_huber_loss`、
`auxiliary_loss_before/after` 等字段。历史 Brier 模式可显式使用
`--auxiliary-objective service_credit_brier_v1`；其他实验旧 Config 未声明
新字段时仍走历史模式，不会被共享模块悄悄改为新目标。

历史结果和源码快照保持原样。旧 run 的源码哈希与本版不同，不能直接
当作同一 run 续训。后续本版应使用全新 `--output-dir`，例如
`results/auxiliary_utility_v1/xorsgcn`、`results/auxiliary_utility_v1/gcn`。
下文 `results/formal` 和已有 GPU 审查均属于历史 run，不能覆盖或复用其
审查结论；硬编码旧 stage 的 launch 会拒绝重复启动。

## 实现

- `lo_matching.py`：物理指派不变；在可行匹配连通分量中，移除当前 MCS
  资源重新匹配，比较所有受影响 EV，包括经 FCS 服务的 EV。已经分配的
  MCS/FCS 槽位会在两条虚拟分支中分别保留占用，不能重复当成可用供给。
- `lo_reward.py`：可追溯的局部信用账本。成功信用 `.2 + .8*marginal`；
  经济项为**有正有负**的局部系统订单利润差减去实际非服务移动成本。
  所有 EV 结果进入业务账本；无 Low 影响依据的自主 FCS 成功不虚构归属。
- `lo_env.py`：固定 High、正式物理约束、真实事件时间、独立局部奖励，
  不调用旧 reward、旧训练入口或无用旧观测接口。
- `lo_rollout.py`：每步共享一份图；局部 Serve GAE；实际延迟奖励折扣；
  冻结的相对动作效用标签；兼容历史多事件服务信用标签。
- `lo_auxiliary.py`：效用 Huber/历史 Brier 的损失适配，不改变网络。
- `lo_model.py`、`lo_ppo.py`：32 维图输入、64 维图输出、32 维任务空间；
  一个局部 Critic；PPO + 常数系数 `.1` 的动作效用 Huber loss；
  距离同时进入 Actor logits；无 rank loss、无团队奖励/团队 Critic/退火。
- `train.py`：全新训练入口，append 日志、六幅曲线、检查点及源代码快照。
- `test_local.py`：单元、200 步物理对照、完整 PPO/保存恢复入口测试。
- `audit.py`：结果只读审查，逐 episode 对账、CUDA/检查点/源码/种子校验。
- `launch.py`：仅管理自己启动的子进程；独立 session、关闭标准输入、
  持久日志。不会查询后终止其他训练，也不自动重写失败结果。

### 必须保留的解释边界

这是**面向业务的局部学习代理**，不是全局成功率的数学等价奖励：
资源移除贡献不等于该动作相对 Stay 的精确因果贡献；未来失败风险是
当前状态下的启发式估计；多个 MCS 的边际贡献不保证可加。
保留 `.2` 参与信用和主动等待成本是为了可学习性，并非全局 KPI 本身。
补电行驶成本回溯至最近 Low 是明确的归属约定，不冒充反事实识别。
必须最终用独立场景的成功率和营业净收益判断效果，不能仅比较 reward。

收益口径沿用现有仿真：MCS 使用 RC 价、FCS 使用 PG 价计算 EV 订单利润，
扣除实际空闲调度/补电行驶费用，排除 FCS→MCS 内部销售。不将其宣称为
另行重构的严格合并现金流核算。成功口径仍为既有 `is_charged`（匹配成功）。

## 运行

以下 launch 命令记录历史原始 run 的入口，不适用于覆盖已有 stage。
本轮仅实现并验证代码，没有启动长训练。

在项目根目录运行：

```bash
.venv/bin/python -m unittest discover -s experiments/local_outcome_v1 -p test_local.py -v
.venv/bin/python experiments/local_outcome_v1/launch.py --stage gpu_review
.venv/bin/python experiments/local_outcome_v1/launch.py --stage formal
```

正式启动必须先存在与当前源码哈希一致的 GPU 审查报告。GPU 审查各跑 8
个完整 200 步 episode，使用正式更新大小/5 epochs；两款正式训练各从头
3500 episode，不从短跑续训。各 stage 非空目录会拒绝再次启动，避免覆盖。

正式保存目录为 `results/formal/xorsgcn`、`results/formal/gcn`；
各目录下 `checkpoints/` 保存 initial/best/latest/周期检查点。
父目录保存 stdout、worker PID/session 清单、监护进程及完成审查报告。
独立 session 可抵抗退出终端/关闭客户端的常见 SIGHUP，不抵抗主机关机、
管理员终止或系统资源回收。

正式配置：seed42..3541；固定验证4000..4015；保留6000+作为后续冻结测试。
每8轮更新，5 epochs，logical512/micro128，LR3e-4/5e-4，gamma.99、
lambda.95、entropy.01、clip.2；每80轮验证、40轮周期保存、每10次更新清理缓存。
“完成标记”或“已启动”本身不代表训练目标完成：两款3500 checkpoint、
连续日志、事件对账和最终学习/业务审查都必须检查。
