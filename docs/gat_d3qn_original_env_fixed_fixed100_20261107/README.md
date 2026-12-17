# GAT-D3QN original：修复环境Best / Latest固定100场测试

使用修复环境重训练run `env_fixed_retrain_20261105_234449` 的Best1040和Latest1500，先Best后Latest。原模型结构、特征、权重、环境及matching公式不变；训练仍对应original的scheduled-makespan奖励，正式推理不计算奖励。

沿用此前固定场景：seed4100–4199，各200步，300EV、10MCS、5FCS；CPU greedy。checkpoint之间严格串行，单checkpoint内4个独立场景worker，每worker Torch单线程，不占用GPU。

每组预检查运行seed4100两次验证确定性，另与原生TrainingEngine及Agent进行200步观测、动作和全部物理状态一致性核验。原生训练参考使用original自己的RewardConfig，正式测试仅online Q，不构造target Q、优化器、makespan奖励或local-outcome账本。

记录全部8项指标：成功率、FCS+MCS总净收益、FCS平均空闲时间、MCS平均空闲时间、MCS平均移动损耗、MCS平均充电收益（销售收入）、EV平均绕行距离、EV平均等待时间。额外保留移动kWh与公里、平均订单利润及净利润、绕行legacy口径和逐笔匹配记录。

每场核验初值与此前修复环境XORSGAT固定100场一致，保留各EV轨迹与首次筛选电量，禁止reset二次采样和CSV读取，核验绕行新旧口径相等。净收益不重复扣减移动损耗，等待不含行驶及充电。

plan.json记录checkpoint指纹、独立输出目录及集中汇总目录。两组预检查均通过后由launch.py启动systemd后台队列，后台仅等待子进程完成，不实时监测指标。status.json记录阶段，launch.json保存服务名和PID；每组生成逐场CSV、全部指标摘要、匹配明细、REPORT.md和完成标记。全部完成后在extended_results/comparison_among_models生成200场统一汇总及Latest−Best配对差值与95%区间，不覆盖之前四款模型的结果。
