# GAT-D3QN-original与GAT-D3QN对齐记录

用户要求：original只在原始节点特征与reward设计上区别于GAT-D3QN，移除额外全图Q输入。已完成local-Q v2，实现仍位于gat_d3qn_original。

| 项目 | GAT-D3QN | original v2 |
|---|---|---|
| 原始节点特征 | MCS18/FCS10/EV13，四项统计置零 | 保留三类5维手工负载/传输/度数/状态 |
| reward | local outcome v1 | 保留已安排订单makespan增量及团队归属 |
| Q读出 | 当前MCS64＋TopK10×(EV64＋关系3)＋剩余时间1 | 同左，735维 |
| 全部315节点直接展开 | 无 | 无；全图仅参与GAT聚合 |
| GAT/主干/Double-Q/采样 | 两层单头64；512/256/128/128；同一实现 | 同左 |
| gamma | 0.99 | 0.99，修正v1额外使用0.9的差异 |
| 下一状态与bootstrap | 同MCS同Serve；Serve/场景结束终止 | 同左，修正v1跨阶段连接的差异 |
| best选择 | 成功率0.001容差内比较净收益 | 同左，修正v1按makespan回报选择的差异 |
| 学习率/batch/micro/更新次数等 | 默认Config | 除reward配置外逐字段相同 |
| 辅助loss | 无 | 无 |

GAT层forward、QNetwork.forward、Agent.choose/decide、Replay类及TD更新直接复用，不分别维护另一套算法。非编码器参数形状与输出对照一致。

11项检查及GPU8场景/64次更新验收通过。原始特征构建类AST和reward.py与v1完全一致；旧结果475个文件哈希不变。旧代码在revisions/global_q_v1_20261026，旧权重支持legacy推理，不可用于v2续训。

旧76.66%的固定100场景结果属于v1。新的正式训练/测试默认使用results/formal_local_q_v2，本次未开始正式训练，不能把旧结果视作v2表现。
