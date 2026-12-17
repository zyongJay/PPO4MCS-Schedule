# XORSGAT（OURS）共享学习率顺序训练

训练顺序：Actor lr = Critic lr = 0.0001 → 0.001 → 0.005。每组从seed42重新初始化，独立训练1500轮，结果分别保存于lr_0.0001/、lr_0.001/、lr_0.005/；checkpoint、原生训练日志、验证CSV、数值回放审计和convergence_curves.png独立保存。

模型为注册OURS对应的xor_attention_candidate_cross_channel（XORSGAT），不是旧candidate_supply_demand读出版。使用此前已修复的共享仿真环境。相对于env_fixed_retrain_20261105_150431，只修改actor_lr和critic_lr；其余模型结构、奖励、PPO参数、种子、训练预算及checkpoint选择规则一致。

各组均与原seed42初始checkpoint逐张量核验Actor/Critic权重完全相同，优化器状态为空，实际两个Adam优化器lr均为指定值；不会使用预检查权重或已有训练checkpoint进行热启动。训练场景seed42–1541、验证seed4000–4015、每场200步，测试seed4100–4199仍预留。

每组正式训练前检查：CPU原生2轮×16步真实Actor/Critic优化、checkpoint保存加载、优化器lr、初始轨迹及首次筛选电量；正式队列再做同类短GPU启动检查。检查用预算与正式训练隔离。原生入口的输出目录限制通过独立进程内绑定runtime.OUTPUT到本目录解决；模型、训练、环境及PPO源码没有改动，原生参数检查保留。

GPU后台严格串行，仅等待本队列子进程，不等待外部GPU任务且不操作其他用户进程。后台不轮询训练指标。若训练失败，仅在latest checkpoint与CSV提交边界完全一致时按原参数原生续训一次；不调整lr、训练预算或数值检查阈值。仍失败则记录并继续下一组，最终状态明确completed_with_failures，历史日志保留。

queue_pointer.json指向本次控制目录及计划；status.json记录当前阶段；launch.json保存后台服务及PID；training_summary.csv/json汇总各组训练状态和验证集所选Best。各组lr_experiment.json及源码快照记录启动脚本和初始权重证据。所有三组均完成时completed.json记录最终状态。

本次仅训练，不自动启动固定100场测试。已有参考组实际actor_lr=0.0003、critic_lr=0.0005，仍保留在原训练目录；它与共享0.0005组不同，本次不额外训练该组。

## 训练曲线绘图文件

本目录包含独立的plot_comparison.py、plotted_data.csv、manifest.json、
startup_analysis/及preview_before_min_periods40/，仅对应本类实验四组（含基线）。
训练数据来自已完成的修复后环境训练；后续采用旧环境的约定不会改变这些历史记录。

复现：在PPO_v10根目录运行：

```bash
.venv/bin/python -B extended_results/lr_comp/plot_comparison.py
```

图片为lr_training_curves.png/pdf，沿用原单模型2×3布局，
仅绘制平滑实线，各子图有四组legend。业务指标和局部回报采用40轮均值、
min_periods=40；损失按update去重后采用5次更新均值、min_periods=1。
基线图例按约定标为lr=0.0005，实际Actor=0.0003、Critic=0.0005。
plot_files_relocation.json记录本次文件整理和整理前的输入/图片哈希。
