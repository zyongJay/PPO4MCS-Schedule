# 相同交互读出：乘法 / XOR，100固定场景

seed4100–4199，各200step，CPU argmax，原生4统计全开，完整5维当前上下文。
乘法Best240/Latest1500本次新测试；XOR Best880/Latest1500复用已完成的历史同场景结果。
两版Actor65221/Critic82721参数、交互配对及读出、local_outcome_v1和PPO-only相同。
模型功能差异仅为Actor和Critic第二层的XOR/乘法路由；各自从seed42初始化训练1500轮。
正式测试仅Actor，无reward、Critic、辅助loss；每款先核对原生训练入口200步一致性。

| 模型 | Checkpoint | 成功率/% | 净收益/元 | EV延迟/分钟 | MCS成功数 | FCS成功数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 乘法路由交互版 | best240 | 84.5801 | 7681.19 | 6.2806 | 145.50 | 90.86 |
| 乘法路由交互版 | latest1500 | 84.5859 | 7656.90 | 6.1787 | 151.76 | 84.61 |
| XOR路由交互版 | best880 | 85.0187 | 7784.97 | 6.2291 | 146.70 | 90.90 |
| XOR路由交互版 | latest1500 | 85.0666 | 7731.94 | 6.1173 | 149.37 | 88.36 |

成功率逐场景按success/(success+failure)计算后等权平均，未决EV不计失败。
净收益=MCS对EV订单收益+FCS对EV订单收益−MCS非服务移动成本，不重复扣减服务移动成本。
其他指标及场景标准差见summary.csv；配对bootstrap95%区间见paired_differences.csv。
差值方向为乘法−XOR；latest-best为乘法Latest−Best。
区间只反映场景差异，不含多训练种子不确定性。这是重复使用的比较集，并非新盲测集。
