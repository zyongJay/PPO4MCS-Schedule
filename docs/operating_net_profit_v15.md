# XORSGCN / fresh GCN：运营净收益统计

两款模型共用同一套采集、业务指标和六图绘制入口。只调整报表，不改 reward、Lsuccess、选模规则、物理过程或节点特征。

## 新曲线

第六幅图改为 `total_ev_charging_net_profit`：

`MCS对EV订单利润 + FCS对EV利润 - RC_PRICE × (MCS实际调度移动kWh + MCS实际补电行驶kWh)`。

- FCS为MCS补电的销售利润仍不计入。
- World按每步实际位置变化记账；EV服务任务的会合行驶已计入订单利润，不再次扣费。
- 未抵达FCS的补电任务只扣实际已行驶部分，不提前扣整个计划路程。
- 不减去整个 `total_cost`：其中包含已记账的服务成本和电池补电采购，会重复扣费。
- 新增 `mcs_dispatch_movement_kwh`、`mcs_recharge_travel_kwh`、`mcs_nonservice_movement_cost`、`mcs_ev_charging_net_profit`，便于核算。
- 原 `mcs_ev_charging_profit` / `total_ev_charging_profit` 继续保留历史订单利润定义，不静默改名换义。

## 历史兼容

日志版本更新为 `xorsgcn_low_only_six_panel_v4_operating_net_profit`。
历史CSV没有逐轮非服务移动能耗，不能精确补算新净收益；未把缺失费用当作零，也不改写历史日志、checkpoint或旧图。
旧checkpoint仍可加载；继续训练时应选新的报告目录或新 `--artifact-suffix`，防止向旧日志混写新口径。checkpoint目录可以独立设置。
现有旧口径测试报告亦保留；新运行的 paired evaluator 同时输出订单利润和新净收益。

## 退役奖励

旧 global_success_energy/global_efficiency 奖励实现、四个专用训练入口，以及共享World/旧trainer中的专用分支已移除。
当前 outcome reward 与任务辅助loss不变；未来的全局奖励需另行设计，并明确进入实际训练的Low目标。
