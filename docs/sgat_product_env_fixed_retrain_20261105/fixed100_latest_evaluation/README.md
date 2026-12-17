# SGAT Latest1500固定100场与XORSGAT比较

Latest模型使用修复环境重训练的product_attention latest_model.pt（1500轮），沿用Best240已通过的评测实现，单独保存，不修改已有测试。seed4100–4199，各200步，300EV、10MCS、5FCS，CPU greedy，4进程、每进程Torch单线程。全部8项指标及绕行新旧口径均保存。

预检查运行seed4100两次，核验8项指标、初值匹配、无二次电量采样、权重不变，并核验原生训练和推理入口200步观测/动作/物理状态一致。

run_and_compare.py先执行Latest测试，成功后自动运行compare.py；对比SGAT Best240、SGAT Latest1500、修复环境XORSGAT Best1500（复用此前同场景测试）。比较前逐场核验100个场景的种子、初值、电量、轨迹、数据和物理/指标源码，验证所有来源完成标记及校验和。

plan.json记录Latest独立输出及extended_results/comparison_among_models下的统一比较目录。比较目录包含三组摘要和逐场结果副本、统一summary.csv/json、scenarios.csv、配对差值与95%场景bootstrap区间、8指标图（PNG/PDF）、REPORT.md和完成标记。成功率差在报告中用百分点，CSV保留比例差；不将旧环境历史成功率混入。

后台运行，无实时指标监测。pipeline_completed.json表明测试与比较均完成；pipeline_failed.json保留失败原因。
