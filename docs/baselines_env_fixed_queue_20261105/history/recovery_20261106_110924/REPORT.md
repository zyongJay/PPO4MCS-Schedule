# 五模型：修复环境中的串行重训练队列

单一systemd后台服务，严格按照用户指定顺序运行。等待当前乘法SGAT结束并释放GPU后开始；任何时刻只启动一个本队列GPU子进程，不停止其他任务。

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

前一款原生训练退出且GPU释放后才进入下一款；MFCSCN的数据生成、预测器拟合、GPU检查、RL训练也依次执行。后台仅查询服务/GPU可用性来调度，不轮询训练损失或episode指标，不需要实时监测。
每阶段日志及命令保存在runs/<model>/，队列当前阶段写入status.json；每款完整1500轮完成后核对配置、CSV、checkpoint及历史文件校验和。全部完成写completed.json。
若某款失败，保留日志及failed.json、释放GPU后继续下一款；最终状态会明确completed_with_failures，不将失败任务标记完成。来源或数据在排队期间变化会被指纹检查发现。队列未设置自动重启，也未自动安排固定100场评测。
launch.json记录后台服务名和PID；cpu_preflight_completed.json为五款CPU检查结论，audits/为模型身份及环境修复差异审计，preflight/保存逐款CPU/GPU启动检查报告。

```bash
cat /srv/AI_projects/zyongjay/PPO_v10/docs/baselines_env_fixed_queue_20261105/status.json
systemctl --user status ppo-baselines-env-fixed-queue-20261105-234449.service
```
