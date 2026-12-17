# Product / XOR: 100固定场景

seed4100–4199，各200step，cpu argmax；原生4项统计全开，完整5维当前上下文。
Product Best640/Latest1500为本次新测试；XOR Best800/Latest1500复用相同读出版本的历史同场景结果。
正式测试仅Actor，无reward、Critic、辅助loss；每款先核对原生训练入口200步动作/状态一致性。

| 模型 | Episode | 成功率/% | 总净收益/元 | EV等待/分钟 | MCS成功数 | FCS成功数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| product_attention_candidate_supply_demand best | 640 | 85.1854 | 7740.98 | 6.1982 | 147.78 | 90.29 |
| product_attention_candidate_supply_demand latest | 1500 | 85.1076 | 7716.88 | 6.1780 | 149.83 | 88.02 |
| xor_attention_candidate_supply_demand best | 800 | 85.1756 | 7744.58 | 6.0817 | 148.60 | 89.41 |
| xor_attention_candidate_supply_demand latest | 1500 | 85.1775 | 7741.74 | 6.1109 | 150.86 | 87.16 |

成功率逐场景按success/(success+failure)等权平均，未决EV不计失败。
净收益=MCS对EV订单收益+FCS对EV订单收益−MCS非服务移动成本，不重复扣减服务成本。
配对bootstrap95%区间见paired_differences.csv；仅反映场景差异，不包含多训练种子变异。
这些固定场景是重复使用的比较集，并非新的盲测集。
