# Fixed-point latest extension

新增独立曲线`sa-madrl-m-original-fixedpoints`，不替换原`sa-madrl-m` optimized曲线。latest Episode1500从原实验字节一致复制到`models/sa-madrl-m-original-fixedpoints/latest_model_ep1500.pt`；登记在该目录`checkpoint_manifest.json`。不重训、不改变521个Q参数、338点集合或3维论文观测。

配置：EV=300,400,...,1100（9档），MCS40/FCS5；每档4100–4199全100seed，每场200步，共900场。模型CUDA0 online-Q greedy推理，仿真CPU，单进程单CPU线程，最多4个独立worker。mean40/std16、low10kWh、wait20min，物理规则/匹配/定价均来自legacy_environment。

严格沿用既有paired_world reference10+额外MCS独立布置机制和install_environment外生场景生成。调整数量发生在导入core/world前，随后加载同一Q网络和既有场景干预。每场核对对应EV档Static历史结果的完整initial_world_sha256和exogenous_sha256；场景数量/步数/实际实体数均检查。原训练全部184项来源、轨迹、原权重和本地副本、legacy拓展模块、参考结果及本入口均哈希冻结。

八项指标与既有曲线相同，额外保留全部旧业务字段、MCS/FCS收益分项、总MCS cost以及实际位置和legacy两种绕行。MCS平均移动成本为总成本/40，平均销售收入按40辆计算；不重复扣成本。测试不构造target、不计算reward、不更新网络；结束核对网络哈希。

最大EV1100先完成200步CUDA验收，其他8档进行8步CUDA验收；全部通过后正式并发。逐场CSV落盘、异常场景重试、其他档继续；恢复仅复用同一来源和协议的既有场景。完成全900场后，自动将新模型与原八模型合并为81组/8100场，重绘8张PNG及SVG。更新前备份原tables/figures/results_manifest到archive/before_fixedpoints_20261109；旧逐场数据只读，不重测。

入口：`python -B -u .../code/fixedpoints_extension/experiment.py`；后台日志与进度在`_run/fixedpoints_extension/`。结果在`models/sa-madrl-m-original-fixedpoints/ev<N>/`。绘图入口`plot_comparison.py`，维持原有图文件名。
