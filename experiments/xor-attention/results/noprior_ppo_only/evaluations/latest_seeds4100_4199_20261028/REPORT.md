# XOR-Attention noprior λ=0：100固定场景

第1500轮latest；best第1500轮的Actor/Critic权重逐张量相同，故只执行一次测试。
种子4100–4199，与训练/验证不重叠；每场景200步，GPU Actor-only argmax。
三类节点四项邻域统计保持屏蔽；正式测试不计算reward、Critic、辅助标签或辅助loss。
首场景完整200步与训练引擎逐步核对输入、动作和物理状态；其他模型复用既有逐场景记录，未重跑。

| 模型（均latest1500） | 成功率/% | 总净收益/元 | EV等待/分钟 |
| --- | ---: | ---: | ---: |
| XOR-Attention λ=0 | 84.6729 | 7690.40 | 6.2441 |
| XOR-Attention Geometry λ=.01 | 84.6194 | 7634.26 | 6.2304 |
| XOR-Attention Utility λ=.1 | 83.8701 | 7649.71 | 6.3644 |
| GAT-MAPPO PPO-only | 84.1219 | 7665.20 | 6.5397 |

成功率=匹配成功数/(匹配成功数+失败数)，逐场景等权均值；未决EV不计失败。
净收益=MCS服务订单收益+FCS对EV订单收益−MCS实际预调度及补电行驶成本；不重复扣除赴约成本。
EV等待仅含匹配前等待，不含赴约、绕行和充电。
场景间标准差及其他业务指标见summary.csv，逐场景数据见ppo_only/scenarios.csv。
paired_differences.csv为λ=0减各对照的配对95%bootstrap区间；只反映场景、不反映训练种子变异。
