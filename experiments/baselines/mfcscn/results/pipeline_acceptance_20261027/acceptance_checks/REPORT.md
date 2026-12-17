# MFCSCN完整训练入口验收

- 总入口：train_all.sh / launch.py。
- 正式计划：1500个场景采集预测数据→LightGBM100轮→PPO1500 episode，每场景200步。
- 23项检查通过，包含5项新流水线检查：顺序、失败阻断、阶段续接、锁与采集恢复。
- 实际短程流水线完成6个40步预测场景、LightGBM拟合和3 episode PPO。
- 在collect、lightgbm边界停止后均可--resume续接；重复恢复不重跑已完成阶段。
- 模拟最终checkpoint已写但完成标记缺失，成功恢复标记，模型哈希、阶段执行次数及阶段日志均未改变。
- 从项目目录外调用shell入口通过；原有公共仿真和baseline来源文件未改动。
- 正式results/full_training目录未创建，正式训练未启动。
