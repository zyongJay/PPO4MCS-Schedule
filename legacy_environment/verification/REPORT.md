# 旧环境恢复验证（2026-11-08）

已恢复344份原生源码文件，逐文件与旧快照一致；6款学习模型全部训练源码哈希、登记的旧checkpoint、冻结预测器和轨迹数据校验通过。
主目录当前修复后源码继续保留。旧环境的运行时导入全部来自legacy_environment，MFCSCN仅共享第三方LightGBM依赖。

八款模型各抽查seed4100、300EV/10MCS/5FCS、200步；另抽查XORSGAT的500EV/20MCS和电量均值30/标准差8。所有完成的抽查初始状态哈希及共同数值字段与历史metrics_v2记录一致（绝对容差1e-8）。

| 验证目录 | 模型 | EV/MCS | mean/std | 对照字段数 | 实际位置绕行km | legacy绕行km |
| --- | --- | --- | --- | ---: | ---: | ---: |
| verification/Greedy-gap_seed4100 | Greedy-gap | 300/10 | 40/16 | 52 | 1.8369924215 | 1.9350226966 |
| verification/MFCSCN_seed4100_with_dependency | MFCSCN | 300/10 | 40/16 | 53 | 1.8000080106 | 1.8821414843 |
| verification/Static_seed4100 | Static | 300/10 | 40/16 | 52 | 1.7812348656 | 1.8772013454 |
| verification/XORSGAT_seed4100 | XORSGAT | 300/10 | 40/16 | 53 | 1.8371439170 | 1.9171159835 |
| verification/XORSGAT_seed4100_ev500_mcs20 | XORSGAT | 500/20 | 40/16 | 53 | 1.4538289488 | 1.5870355782 |
| verification/XORSGAT_seed4100_mean30_std8 | XORSGAT | 300/10 | 30/8 | 53 | 1.8822537341 | 1.8822537341 |
| verification/final_XORSGAT_seed4100 | XORSGAT | 300/10 | 40/16 | 53 | 1.8371439170 | 1.9171159835 |
| verification/gat-d3qn-original_seed4100 | gat-d3qn-original | 300/10 | 40/16 | 53 | 1.7702937450 | 1.8652605740 |
| verification/gat-mappo_seed4100 | gat-mappo | 300/10 | 40/16 | 53 | 1.7658908656 | 1.8458629322 |
| verification/handcrafted(4prior)_seed4100 | handcrafted(4prior) | 300/10 | 40/16 | 53 | 1.6371186004 | 1.7192520742 |
| verification/sa-madrl-m_seed4100 | sa-madrl-m | 300/10 | 40/16 | 53 | 1.7698200351 | 1.8494428786 |

初次MFCSCN检查发现LightGBM依赖尚未链接，已链接原有.deps并重试通过；失败日志保留在run_results.json，没有标记为成功。
这里只进行恢复复现抽查，没有重跑历史100场或全量扩展网格。逐场输入、指标、导入路径和校验结果见各运行目录；完整汇总见completed.json。
