# 旧环境 MCS40/FCS5：补充EV800、900、1000、1100

沿用原EV300–700对比的8款策略：XORSGAT Best880、gat-mappo、
handcrafted(4prior)（实际NodeOnly）、Static、MFCSCN、sa-madrl-m optimized、
gat-d3qn-original及Greedy-gap。六款学习模型使用compared_models_checkpoints
清单中的原权重，MFCSCN使用同一份冻结预测器。规则策略无checkpoint。

显式加载PPO_v10/legacy_environment中的旧源码，保留旧轨迹reset和二次电量采样，
不导入主目录当前修复后的环境。原生模型、特征、归一化、物理和计价规则保持不变；
仅扩展实体数量，权重严格加载，不增加或更新学习参数。

新增4种EV数量×8款策略×100场=3200场。MCS=40、FCS=5，seed4100–4199，
每场200步，电量均值40/标准差16，低电量阈值10kWh，最大等待20分钟。
学习策略在GPU0 greedy推理，仿真及两款规则策略在CPU执行，单进程单CPU线程。

记录8项指标：成功率、FCS+MCS总净收益、FCS平均空闲、MCS平均空闲、
MCS平均移动损耗（全车队移动成本/40）、MCS平均充电销售收入、EV平均绕行、EV平均等待。
同时保存实际位置和legacy两种绕行口径；MCS/FCS收益分项、匹配数及原始成本均保留。

启动顺序：先以CPU完整复现旧EV700/MCS40的XORSGAT seed4100，核对初值和历史数值；
再逐配置进行启动检查（EV1100为200步，其他为8步），核对同EV不同模型的场景初值。
启动检查并发2，正式并发按实测显存确定，最多4。正式测试不等待其他用户任务，
不操作其他进程；没有额外监测进程。

成功场景逐场落盘，失败场景单独记录并重试，其他模型/配置继续；
只有全部100场完成且输入与权重未变才生成该组completed.json。
重新启动时校验配置和源码后复用已完成场景，不覆盖历史EV300–700结果。

## 文件

- `models/<策略>/ev<N>/`：新增逐场结果、摘要、manifest、进度和完成标记。
- `_run/`：计划、源码快照、旧环境复现证明、预检查、后台日志、进度及完成状态。
- `tables/`：完成后生成新增32组摘要，以及合并旧点后的72组/7200场数据。
- `figures/`：完成后生成EV300–1100的8项对比曲线（PNG/SVG）。
- `code/`：独立启动、测试和绘图脚本。

旧EV300–600点为已有GPU结果，EV700为已有CPU结果；这些旧点只读引用，
在合并表和manifest中明确标记设备及复用状态。CPU/GPU浮点差异可能影响近似并列动作，
不会把EV700标成新GPU测试。

启动/恢复：在PPO_v10下运行`.venv/bin/python -B extended_results/comparison_among_models/ev800_1100_mcs40_fcs5_gpu/code/launch.py`。

## 2026-11-09追加固定点版本

按用户要求，新增`sa-madrl-m-original-fixedpoints`，使用原实验latest Episode1500权重，复制至本目录`models/sa-madrl-m-original-fixedpoints/latest_model_ep1500.pt`并登记哈希。保持旧八模型的数据及曲线，不替换原`sa-madrl-m` optimized。

新模型EV300–1100每100一档、MCS40/FCS5、每档seed4100–4199，共900场；全程CUDA0贪心online-Q推理，仿真CPU，最多4个独立进程。九档GPU预检查通过，EV1100检查完整200步。每场严格核对旧Static同档初始世界和外生哈希，复用已有reference10+独立额外MCS的场景扩展机制。无训练、无reward、无target、无参数更新。

入口与说明在`code/fixedpoints_extension/`；后台服务`ppo-sa-fixedpoints-mcs40-ev300-1100-gpu-20261109.service`；日志与进度在`_run/fixedpoints_extension/`。结果写`models/sa-madrl-m-original-fixedpoints/ev<N>/`。全部900场结束后自动合并为9模型×9档=81组/8100场，更新本目录原8张PNG/SVG曲线和tables/results_manifest。更新前备份原图表到`archive/before_fixedpoints_20261109/`；旧原始场景文件只读。
