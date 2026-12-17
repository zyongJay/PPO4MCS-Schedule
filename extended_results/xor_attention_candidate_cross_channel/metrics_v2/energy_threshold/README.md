# threshold × EV平均剩余电量

2026-11-11按用户要求扩展为完整网格：

- threshold：5、10、15、20 kWh。
- 正态分布电量均值：25、30、35、40、45、50、55、60 kWh。
- 保留原来的15组（threshold5/10/15 × mean30/35/40/45/50），不重复评测。
- 补充17组：threshold20×全部8个mean；mean25/55/60×原3个threshold。

使用独立恢复的旧环境 `PPO_v10/legacy_environment` 和登记的旧
`compared_models_checkpoints/XORSGAT_best_ep880.pt`。EV300/MCS10/FCS5、
电量标准差16、最大匹配等待20分钟、每场200步、CPU greedy，
每组100场（seed4100–4199）。新增1700场，合并后32组/3200场。

保持旧协议：构造阶段使用原40/16电量和threshold10筛选轨迹，
reset阶段才按实验mean/16二次采样，threshold作用于正式场景及后续状态转换；
不裁剪电量、不改变匹配、计价或物理规则。mean是分布参数，实际抽样均值另行记录。
各组合逐seed核对轨迹和位置的exogenous哈希，确保干预变量以外的场景一致。

记录8项指标：成功率、FCS+MCS总净收益、FCS平均空闲、MCS平均空闲、
MCS平均移动损耗、MCS平均充电销售收入、EV平均绕行距离、EV平均等待时间。
同时记录legacy绕行口径、实际初始电量统计及收益分项。

## 目录

- 原15组图表仍在本目录，保留原样。
- 所有逐组数据在上级 `cells/ev300_mcs10_mean<mean>_std16_wait20_low<threshold>/`。
- `_supplement_20261111/`：本次补充的代码、计划、保护输入哈希、源码快照、
  原场景复现检查、17组完整200步预检查、日志、进度及完成标记。
- `expanded_grid/`：补测全部完成后生成32组汇总、3200场逐场数据和8项扩展对比图。

后台4个独立CPU进程，每进程单线程。逐场落盘、失败场景隔离重试，
成功组不重跑；所有新组完成、权重和保护输入未变才生成最终完成标记和合并图。
预检查和正式测试均不更新模型。没有额外实时监测进程。

从PPO_v10启动或恢复：

```bash
.venv/bin/python -B extended_results/xor_attention_candidate_cross_channel/metrics_v2/energy_threshold/_supplement_20261111/code/launch.py
```
