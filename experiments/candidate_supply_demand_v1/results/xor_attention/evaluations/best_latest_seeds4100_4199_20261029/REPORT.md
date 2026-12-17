# Candidate supply-demand v1: Best / Latest100固定场景

seed4100–4199，各200step，cpu argmax，原生4项统计全开；新模型完整5维当前上下文。
新模型重新测试；old_xor行仅复用历史同场景结果，不重新测试或修改旧模型。
正式测试不计算reward、Critic、辅助项；每款首场景单独进行原训练入口200步一致性检查。

| 模型 | Checkpoint | 成功率/% | 总净收益/元 | EV等待/分钟 | MCS成功数 | FCS成功数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| candidate_supply_demand_v1 best | 800 | 85.1756 | 7744.58 | 6.0817 | 148.60 | 89.41 |
| candidate_supply_demand_v1 latest | 1500 | 85.1775 | 7741.74 | 6.1109 | 150.86 | 87.16 |
| old_xor_attention_withprior best | 880 | 84.7209 | 7703.45 | 6.2690 | 146.65 | 90.12 |
| old_xor_attention_withprior latest | 1500 | 84.7383 | 7663.41 | 6.1922 | 150.34 | 86.47 |

成功率逐场景按success/(success+failure)计算后等权平均，未决EV不当作失败。
净收益=MCS订单收益+FCS对EV订单收益−MCS非服务移动成本；不再次扣减MCS cost。
其余指标与逐场景标准差见summary.csv；配对bootstrap95%区间见paired_differences.csv。
区间仅反映场景变异，不包含多训练种子变异；4100–4199是历史复用比较集，并非新盲测集。
