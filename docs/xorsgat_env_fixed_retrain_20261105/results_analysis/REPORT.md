# XORSGAT训练结果检查

训练已完成1500轮、188次PPO更新，完成时间2026-11-05 17:27:53 +08:00。新Best与Latest均为第1500轮，其Actor/Critic权重完全相同；旧Best为第880轮。

## 各自最佳checkpoint的验证结果

验证集均为seed4000–4015，共16场，200步；每个训练运行使用其对应的环境初始条件。

| 指标 | 修复前Best880 | 修复后Best1500 | 差值 |
| --- | ---: | ---: | ---: |
| 成功率（匹配成功/已终止EV） | 86.1827% | 86.8535% | +0.6707个百分点 |
| MCS+FCS运营净收益 | 7974.31 | 8176.82 | +202.52（+2.54%） |
| 每MCS局部回报 | 5.9727 | 6.5365 | +0.5638 |
| EV平均等待时间 | 5.7335min | 5.8834min | +0.1499min |

等待时间来自metrics_v15_xorsgcn.episode_business_metrics：resolved EV的wait_time_steps×5min均值，不含充电行驶/绕行/充电过程时间。成功指已匹配充电，不保证物理充电过程已结束；与训练日志原定义一致。

## 曲线与稳定性

两次训练的前100轮平均训练成功率为81.02%和80.49%；最后100轮为85.18%和85.24%。两次后段训练成功率接近，修复后后段局部回报与净收益较高。训练episode按固定seed依次变化，后段训练平均值与固定验证集反映的内容不同。

核心损失、指标没有NaN/Inf。修复后最大reward对账误差1.42e-14，最大margin对账误差3.64e-12。最大原始replay误差2.29e-05；有3次触发既有数值复核并通过，未修改容差或PPO实现。

## 解释边界

取消reset重新采样后，保留首次筛选电量，使需要充电的EV总体增加；旧数据中存在无需充电的EV。修复后的首次采样仍为未截断正态分布，因此极低初始电量EV可能在策略动作前已失败。旧、新运行首轮失败计数、已终止EV分母以及等待起点存在差异。

Best验证场景的平均计数：

```json
{
  "Original environment": {
    "initial_success_count": 3.6875,
    "initial_failure_count": 0.0,
    "success_count": 242.4375,
    "failure_count": 38.8125,
    "resolved_count": 281.25,
    "no_outcome_count": 18.75
  },
  "Fixed environment": {
    "initial_success_count": 4.0,
    "initial_failure_count": 2.75,
    "success_count": 260.1875,
    "failure_count": 39.375,
    "resolved_count": 299.5625,
    "no_outcome_count": 0.4375
  }
}
```

因此表中差值描述“模型在各自环境里的验证表现”，不能单独归因于学到了更好的策略；两次最佳轮数也不同。新的86.85%是16场选模验证成功率，不能直接与旧模型4100–4199正式100场测试85.02%比较。后续判断策略差异需在同一个修复后的固定100场环境中配对测试旧Best880和新Best1500；本次仅读取训练结果，没有启动该评测。

图表：validation_comparison.png/pdf为验证曲线；training_comparison.png为训练曲线叠加。comparison.csv包含最佳checkpoint、最终checkpoint和最后100轮训练的指标差值。summary.json包含检查依据、各CSV指纹及数值诊断。原始结果目录未改写。
