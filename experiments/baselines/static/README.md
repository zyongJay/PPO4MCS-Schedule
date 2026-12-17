# Static

`policy.py`实现Serve阶段始终Stay，空闲时不主动向quasi预调度。
被当前全局匹配器分配IEV后，原仿真自动执行移动与充电。
保留与主方法一致的High补能、FCS分配、安全检查和option时钟，允许补能移动。
该定义不同于历史禁止补能的NoSchedule，不能复用其历史成绩。

运行入口：`evaluate.py`；代码及结果均位于本目录，结果在`results/`下按运行独立保存。
全部公共约定、验证与参数说明见上级`README.md`。

```bash
.venv/bin/python experiments/baselines/static/evaluate.py --purpose smoke --seeds 4100 4101
.venv/bin/python experiments/baselines/static/evaluate.py --seed-start 4100 --scenario-count 100
```

以上命令从`/srv/AI_projects/zyongjay/PPO_v10`运行；默认200步。不需要checkpoint或训练。

当前实现不构建模型观测或全局状态，不计算reward/反事实信用，不保存逐决策或奖励事件；只输出业务指标和复现配置。
