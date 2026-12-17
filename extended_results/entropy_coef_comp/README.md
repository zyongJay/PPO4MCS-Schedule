# XORSGAT 熵系数扩展训练

四组独立训练按 `entropy_coef=0.1 → 0.05 → 0.005 → 0.001` 顺序在CUDA上执行，每组从seed42重新初始化，训练1500轮。结果分别保存在 `entropy_coef_0.1/`、`entropy_coef_0.05/`、`entropy_coef_0.005/`、`entropy_coef_0.001/`。

## 配置

以修复后两层XORSGAT为基线，只改变熵系数：Actor lr=0.0003，Critic lr=0.0005，每个通道32维，保持原交叉通道读出、奖励、特征和环境。原基线entropy_coef=0.01，位置见 `baseline_reference.json`，不重复训练基线。

Actor目标为 `PPO_clip_loss - entropy_coef * policy_entropy`；Critic损失不含熵项。短训会核对记录的Actor总损失是否符合这一公式。

其他配置：每轮200步、8轮采样后更新、5个PPO epoch、minibatch512/microbatch128，每80轮使用4000–4015共16个场景验证，训练种子42–1541，4100–4199保留为后续测试。所有模型的初始Actor/Critic权重均与原seed42基线逐张量核对一致，优化器从空状态开始。

## 记录

每组保存initial、best、latest及定期checkpoint、训练与验证CSV、业务/奖励事件、收敛曲线、源码快照和初始权重证明。Checkpoint元数据包含真实熵系数、学习率及熵实验控制源码哈希。

沿用此前用户要求的重放差异处理：有限数值的重放误差、概率或KL差异仅记录并继续，非有限值及原损失/梯度检查保留。该设置在每组 `replay_check_policy.json`、checkpoint元数据、`numeric_replay_advisory.jsonl` 及原数值审计文件中明确记录。原生模型、PPO和环境文件未修改。

`_queue_20261107/plan.json` 保存完整配置、源码/数据/基线哈希。该目录的 `preflight/` 保存四组CPU短训结果；队列在每组正式训练前另执行CUDA短训，短训权重不进入正式运行。

根目录 `status.json` 为队列状态，`launch.json` 为后台服务信息；`training_summary.csv` 在每组结束时更新。日志位于 `_queue_20261107/runs/entropy_coef_值/formal_training.log`。每组训练成功必须通过1500轮、188次更新以及checkpoint和CSV完整性核验。

队列内部并发数为1，不等待其他用户进程。若异常退出且checkpoint与CSV边界一致，会尝试一次保持配置及本次重放策略的恢复；仍失败时保留错误并继续下一组。此队列不自动启动固定100场景测试，也不持续实时监测训练指标。

## 训练曲线对比

`entropy_coef_training_curves.png` / `.pdf` 将新增四组熵系数0.1、0.05、0.005、0.001叠加到同一张2×3图中。沿用此前lr和聚合层数对比图的风格：18×9英寸、130dpi、原生英文标题和Episode横轴，仅绘制平滑实线，每个子图均有四组legend。

局部回报、成功率、平均等待时间和总净收益采用40轮滑动平均，min_periods=40，从Episode40开始显示。Actor/Critic损失按update_index去重保留首次出现轮次，再取5次PPO更新滑动平均，min_periods=1。成功率使用0–1小数口径。

原始训练数据未修改。绘图数据保存在 `entropy_coef_training_curves_data.csv`，配置与源文件哈希保存在 `entropy_coef_training_curves_manifest.json`。复现命令：`.venv/bin/python -B extended_results/entropy_coef_comp/plot_comparison.py`。
