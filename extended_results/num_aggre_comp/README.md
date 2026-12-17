# XORSGAT 聚合次数扩展实验

新增训练按 `K=1 → 3 → 4` 顺序运行，每组从 seed=42 重新初始化，训练1500轮；本队列与 `extended_results/lr_comp` 的学习率队列并行。各组分别保存在 `num_aggre_1`、`num_aggre_3`、`num_aggre_4`。

## 实验控制

- Actor与Critic均使用K个独立参数的图消息传递层；第一层及后续层直接复用原生XOR-Attention计算核，后续层正边交换B/U、负边保持B/U。
- Actor自身、候选EV及交叉通道交互读取第K层；需求/供给上下文池化始终读取第1层。K=1时两部分均使用第1层。Critic读取最终B/U拼接。
- 每通道32维、拼接64维、单头、Q/K为16维；Actor的330维读出及其他模块不变。
- 使用修复后的环境；EV位置对应自己的轨迹，reset恢复首次通过筛选的电量，不做第二次电量采样。
- 保持真实两层基线的学习率：Actor=0.0003，Critic=0.0005。本实验只改变聚合层数。
- 其他配置保持两层修复基线：每场200步、8场更新、5个PPO epoch、minibatch512/microbatch128、每80轮使用4000–4015共16个验证场景。训练种子42–1541；4100–4199保留作后续测试。
- 所有共同模块的初始权重与原两层seed42基线逐张量一致；新增层在本地独立随机流初始化，不改变其他模块权重及全局随机流。每个深度的优化器只包含当前有效参数。

| K | Actor参数 | Critic参数 | 训练结果 |
|---|---:|---:|---|
| 1 | 58053 | 75553 | `num_aggre_1/` |
| 2 | 65221 | 82721 | 原修复基线，见 `baseline_reference.json` |
| 3 | 72389 | 89889 | `num_aggre_3/` |
| 4 | 79557 | 97057 | `num_aggre_4/` |

两层基线位于 `experiments/candidate_cross_channel_v1/results/xor_attention/env_fixed_retrain_20261105_150431`。新的两层实现已验证原始权重、输出、梯度完全一致，因此无需重复训练两层。

## 文件与运行

实现独立放在 `experiments/candidate_cross_channel_v1/num_aggre/`；原模型、环境及PPO文件均未修改，避免影响正在运行的学习率实验。训练和推理加载器根据checkpoint配置重建深度，并严格检查版本与参数。

`_queue_20261107_012641/plan.json` 保存完整配置和源码/数据/基线哈希；`architecture_tests.log` 保存架构验证；`preflight/` 保存三个深度的CPU、CUDA实际短训与CPU断点恢复检查。短训参数不进入正式训练。

`status.json` 为队列状态；`launch.json` 记录后台服务；`training_summary.csv` 在每组结束时更新。正式运行日志位于 `_queue_20261107_012641/runs/num_aggre_K/formal_training.log`。每组保留初始、best、latest和定期checkpoint、训练/验证CSV、数值重放审计、收敛曲线、源码快照、初始权重证明及资源用量。`updates.csv` 包含PPO耗时及显存峰值。

队列使用独立锁 `.num_aggre_gpu_training_queue.lock`，不等待lr队列或其他用户进程。若训练异常，仅在checkpoint与CSV边界一致时尝试一次保持原配置和原数值阈值的恢复；恢复失败会记录错误并继续下一组，不会标为训练成功。此队列不自动执行100个固定场景测试。

单组训练入口示例（输出目录须为全新目录）：

```bash
.venv/bin/python -B -m experiments.candidate_cross_channel_v1.num_aggre.train \
  --num-aggre 3 --device cuda \
  --output-dir extended_results/num_aggre_comp/manual_k3
```

## 训练曲线绘图文件

本目录包含独立的plot_comparison.py、plotted_data.csv、manifest.json、
startup_analysis/及preview_before_min_periods40/，仅对应本类实验四组（含基线）。
训练数据来自已完成的修复后环境训练；后续采用旧环境的约定不会改变这些历史记录。

复现：在PPO_v10根目录运行：

```bash
.venv/bin/python -B extended_results/num_aggre_comp/plot_comparison.py
```

图片为num_aggre_training_curves.png/pdf，沿用原单模型2×3布局，
仅绘制平滑实线，各子图有四组legend。业务指标和局部回报采用40轮均值、
min_periods=40；损失按update去重后采用5次更新均值、min_periods=1。
基线图例按约定标为lr=0.0005，实际Actor=0.0003、Critic=0.0005。
plot_files_relocation.json记录本次文件整理和整理前的输入/图片哈希。
