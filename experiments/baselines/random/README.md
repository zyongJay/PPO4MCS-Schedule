# Random

`policy.py`在当前合法动作中均匀采样，包括Stay与安全筛选后的Top-K quasi，概率均为`1/N_legal`。
当前K=10，最多9个quasi；padding永不被选择；无quasi时只选Stay。
选中quasi时移动目标为其当前位置，实际IEV服务仍由当前全局匹配器分配。
保留与主方法一致的High补能、FCS分配、安全检查和option时钟。
该定义不同于历史有quasi时排除Stay的random-walk，不能复用其历史成绩。

运行入口：`evaluate.py`；代码及结果均位于本目录，结果在`results/`下按运行独立保存。
全部公共约定、验证与随机数定义见上级`README.md`。

```bash
.venv/bin/python experiments/baselines/random/evaluate.py --purpose smoke --seeds 4100 4101
.venv/bin/python experiments/baselines/random/evaluate.py --seed-start 4100 --scenario-count 100
```

以上命令从`/srv/AI_projects/zyongjay/PPO_v10`运行；默认200步。不需要checkpoint或训练。

当前实现不构建模型观测或全局状态，不计算reward/反事实信用，不保存逐决策或奖励事件；只输出业务指标和复现配置。
