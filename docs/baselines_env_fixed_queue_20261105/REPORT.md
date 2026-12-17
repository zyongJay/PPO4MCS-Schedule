# 五模型：修复环境中的串行重训练队列

单一systemd后台服务，严格按照用户指定顺序运行。按11月6日用户最新指令，先续训SGAT，再运行五款基线；与其他用户GPU进程并行，本队列内仍只启动一个GPU子进程，不停止其他任务。

| 顺序 | 模型 | 实际入口 | 正式输出目录 | CPU启动检查 |
| --- | --- | --- | --- | --- |
| 1 | gat-mappo | experiments.baselines.gat-mappo.train | /srv/AI_projects/zyongjay/PPO_v10/experiments/baselines/gat-mappo/results/env_fixed_retrain_20261105_234449 | 通过：采样、更新、保存/加载 |
| 2 | handcrafted(4prior) | experiments.baselines.nodeonly.train | /srv/AI_projects/zyongjay/PPO_v10/experiments/baselines/nodeonly/results/env_fixed_retrain_20261105_234449 | 通过：采样、更新、保存/加载 |
| 3 | MFCSCN | experiments.baselines.mfcscn.train | /srv/AI_projects/zyongjay/PPO_v10/experiments/baselines/mfcscn/results/env_fixed_retrain_20261105_234449/ppo | 通过：采样、更新、保存/加载 |
| 4 | sa-madrl-m | experiments.baselines.sa_madrl_m_optimized.train | /srv/AI_projects/zyongjay/PPO_v10/experiments/baselines/sa_madrl_m_optimized/results/env_fixed_retrain_20261105_234449 | 通过：采样、更新、保存/加载 |
| 5 | gat-d3qn-original | experiments.baselines.gat_d3qn_original.train | /srv/AI_projects/zyongjay/PPO_v10/experiments/baselines/gat_d3qn_original/results/env_fixed_retrain_20261105_234449 | 通过：采样、更新、保存/加载 |

## 环境与可比性

全部使用修复后的仿真环境：恢复各EV自身轨迹起点及首次筛选电量，reset不重新采样。预检查对实际World.init_world/reset_world检查轨迹和缓存电量，阻止reset中正态采样和CSV读取。
每款模型保留其原有算法、奖励、特征、超参数、1500轮训练及200步场景；训练seed42–1541、验证4000–4015，预留4100–4199测试种子。handcrafted(4prior)明确使用NodeOnly；SA-MADRL-M明确使用optimized版本；GAT-D3QN明确使用original版本。
所有5款的原生训练入口已依次完成CPU小规模启动检查：2轮×16步、真实优化器更新、checkpoint保存并加载、模型版本与源码指纹检查；测试用权重不用于正式训练。
正式队列在每款训练前额外执行同类短GPU启动检查，通过后才从seed42新初始化并按原超参数完整训练。每款独立输出、原生源码快照、日志及checkpoint，不覆盖历史结果。SA-MADRL-M原历史运行使用CPU，本次按顺序使用CUDA，其余超参数保持原样。

## MFCSCN完整流程

顺序到第三款时，先在修复后的独立物理环境中生成1500场（seed42–1541、每场200步）预测数据；沿用原80%/20%场景划分、100棵LightGBM树及原参数，训练新预测器；随后用该预测器进行GPU启动检查及1500轮RL训练。
CPU预检查只用了3场预测数据和独立检查用预测器，正式流程不会复用检查用预测器或旧环境预测器。MFCSCN的RL仍使用其现有forecast-quasi-MAPPO/local_outcome_v1实现，与注册对比checkpoint一致，没有替换成独立部署动作版RL。

## 队列行为与产物

前一款原生训练子进程退出后才进入下一款；MFCSCN的数据核验、预测器拟合（若需要）、GPU检查、RL训练也依次执行。当前调度不等待外部GPU进程结束，不轮询训练损失或episode指标，不需要实时监测。
每阶段日志及命令保存在runs/<model>/，队列当前阶段写入status.json；每款完整1500轮完成后核对配置、CSV、checkpoint及历史文件校验和。全部完成写completed.json。
若某款失败，保留日志及failed.json、释放GPU后继续下一款；最终状态会明确completed_with_failures，不将失败任务标记完成。来源或数据在排队期间变化会被指纹检查发现。队列未设置自动重启，也未自动安排固定100场评测。
launch.json记录后台服务名和PID；cpu_preflight_completed.json为五款CPU检查结论，audits/为模型身份及环境修复差异审计，preflight/保存逐款CPU/GPU启动检查报告。

```bash
cat /srv/AI_projects/zyongjay/PPO_v10/docs/baselines_env_fixed_queue_20261105/status.json
# 实际恢复服务名记录在同目录launch.json的unit字段
```

## 2026-11-06结果检查与恢复

原队列五款GPU启动检查均因控制脚本错误读取`cuda_output`而失败；计划实际字段为`gpu_output`。因此五款均未进入正式RL训练，CPU启动检查通过不代表正式训练完成。失败记录、原脚本和日志已归档至`history/recovery_20261106_110924/`，保留原有证据。

乘法SGAT已有1488/1500轮及186次更新，更新187前触发严格PPO数值回放检查，误差2.09808349609375e-05略高于2e-05阈值。最佳checkpoint为第240轮，16场验证成功率86.74963665%、总净收益8199.642355元；这些是验证结果，尚非固定100场测试。保留latest checkpoint，不修改PPO源码、阈值及训练超参数；恢复队列先按原配置尝试原生断点续训一次，若失败则记录并继续五款基线。

已将CUDA启动路径统一映射到gpu_output，CPU路径仍使用cpu_output，正式训练目录独立；3项路径回归测试通过。所有控制脚本语法检查通过，各模型原生源码指纹保持不变。

MFCSCN原队列已完成1500场预测数据（01:01:08）及100棵树的新预测器（01:01:26）。恢复前重新核验全部1500个数据分片、源文件/配置、数据manifest及模型校验和，并成功加载预测器。恢复时使用原生--resume核验完整数据，不重复采集；复用这次修复环境生成的新预测器。其模型SHA256为`2efa173c0c6c643d6bbadf8f8d3261f5a2360f90e184177ef4caf9c2c0a007c3`。

恢复服务使用独立recovery时间戳命名，实际名称及PID见launch.json；status.json是本次恢复队列状态。GPU被其他用户占用时仅等待，不干预对方进程。仍按SGAT续训、GAT-MAPPO、NodeOnly、MFCSCN、SA-MADRL-M optimized、GAT-D3QN original顺序执行，每款正式训练前先通过短GPU启动检查。

上述等待与SGAT优先策略已被用户后续指令取代：11月6日11:16停止当时仍处于等待状态、未产生训练子进程的队列，归档其状态及启动信息。plan.json现设置wait_for_external_gpu_processes=false、resume_sgat_before_baselines=false，从GAT-MAPPO立即开始，之后仍按五款原顺序串行运行。保持模型参数及独立结果路径不变，其他用户进程不受操作。

用户随后要求改为SGAT续训优先。已停止本队列，GAT-MAPPO当时仅完成GPU启动检查、正式运行尚在初始验证，未产生训练CSV或checkpoint；其部分目录改名为`env_fixed_retrain_20261105_234449_interrupted_before_sgat_<时间戳>`保留，后续正式训练从头开始。既有GAT-MAPPO GPU检查通过报告及独立检查权重保留，重新核验配置/源码/完成标记后复用检查结论，不用于正式模型初始化。最新plan.json设置resume_sgat_before_baselines=true、wait_for_external_gpu_processes=false。SGAT仍按原配置从latest1488尝试续训一次，随后依次运行五款基线；若SGAT续训失败则保留错误并继续基线。
