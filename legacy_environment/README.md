# 独立恢复的旧仿真环境

用户于2026-11-08明确：后续扩展实验沿用旧环境及
`../extended_results/compared_models_checkpoints/manifest.json` 中的旧权重，
以保持既有扩展实验一致、避免大规模重新测试。主目录当前已修复的环境源码继续保留。
此目录保留修复前的轨迹reset逻辑和reset阶段二次电量采样，不包含后来的环境修复。

`demo/`、`experiments/` 原样复制自旧扩展评测的源码快照；共享World及MFCSCN
独立物理副本均已恢复。`restoration_manifest.json` 记录逐文件来源与SHA256。
原生源码不改动；独立采集器仅调整输出目录，所有新增结果保存为独立运行。
数据和checkpoint通过符号链接共享，只读使用，不复制大文件，不改动已有结果。
MFCSCN的第三方LightGBM依赖通过独立的 `.deps` 符号链接复用，不加载主目录的环境源码。

## 使用入口

从PPO_v10主目录执行；每次运行使用独立Python进程：

```bash
.venv/bin/python -B legacy_environment/evaluate.py --verify-only
.venv/bin/python -B legacy_environment/evaluate.py --model XORSGAT --seeds 4100 --require-history
.venv/bin/python -B legacy_environment/evaluate.py --model XORSGAT --seeds 4100-4199
.venv/bin/python -B legacy_environment/evaluate.py --model gat-mappo --ev 500 --seeds 4100-4199
```

可选参数：`--model`、`--ev`、`--mcs`、`--mean`、`--std`、`--wait`、`--low`、
`--seeds`、`--output`。默认仅测试seed4100，不自动启动100场或全网格实验。
默认300EV/10MCS/5FCS，均值40、标准差16，最大等待20分钟，低电量阈值10kWh，
每场200步，CPU greedy。默认输出到本目录 `results/<时间>_<模型>/`，拒绝覆盖已有目录。

支持：XORSGAT、gat-mappo、handcrafted(4prior)（实际NodeOnly）、MFCSCN、
sa-madrl-m（optimized）、gat-d3qn-original、Greedy-gap、Static。
六款学习模型按原清单加载冻结权重；MFCSCN同时加载登记的冻结预测器。
Static/Greedy-gap为规则策略，无checkpoint。乘法SGAT未登记在该权重清单中，
不自动用其他权重替代。

每次检查原始训练源码、checkpoint、预测器及数据哈希，检查导入路径，
禁止导入主目录当前demo/experiments源码。若相应历史metrics_v2记录存在，
自动核对相同seed的初始状态哈希和所有共同数值字段（容差1e-8）；
`--require-history`要求必须有历史记录并通过核对。

记录成功率、总净收益、FCS/MCS平均空闲、MCS平均移动损耗、MCS平均充电销售收入、
EV平均绕行和EV平均等待八项指标，并同时保存legacy平均绕行量。
历史新口径是统计修正，环境物理与计价仍采用旧逻辑，两者须明确区分。
旧环境和修复环境的相同seed不代表实际初始状态完全相同。

## 文件

- `evaluate.py`：隔离的扩展测试入口；只执行显式请求的模型、配置和seed。
- `restoration_manifest.json`：原样恢复文件与来源。
- `verification/`：本次恢复的完整性检查和历史场景复现记录。
- `results/`：后续独立测试输出。
- `../AGENTS.md`：供后续任务读取的默认环境和权重约定。
