# 共享World的轨迹reset修复与训练入口验证

日期：2026-11-05，Asia/Shanghai。

已完成用户要求的三项修改，并验证测试范围内的轨迹错配已消除。

## 源码修改

1. `demo/world.py::World.reset_world()`：
   EV位置恢复到自身保留轨迹的 `track[0]`；保留轨迹、终点和总里程，
   继续通过 `EV.reset()`清理运行状态、重新采样电量并重算需求。
   移除按未筛选CSV行序给EV重新分配起点的逻辑。
2. `demo/environment.py::MultiAgentEnv.reset()`：
   注释 `self.world.reset_world()`；保留初始匹配和观测构建。
3. `experiments/local_outcome_v1/lo_env.py::Engine.__init__()`：
   注释同一调用；保留观测缓存失效、初始匹配和业务指标初始化。

两条训练流均每场新建World，因此入口现在保留构造阶段的位置和电量。
共享reset函数本身仍可以直接调用，并正确恢复自身轨迹起点。
`env.reset()`现在是新建World之后的初始匹配/观测入口，不能用于复用
上一场已经推进过的World；这与用户本次要求一致。

## 回归测试

新增 `demo/test_verify_world_reset.py`，4项测试覆盖14组入口/seed检查。
先在修改前运行，得到14个子检查失败、0个导入或执行错误；
修改后三处代码后，同一套测试全部通过。

| seed | 修改前直接reset错配数 | 修复后的直接reset | demo训练入口 | OURS训练入口 |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 295/300 | 0/300 | 0/300 | 0/300 |
| 4100 | 299/300 | 0/300 | 0/300 | 0/300 |
| 4199 | 296/300 | 0/300 | 0/300 | 0/300 |

其他检查：

- 直接reset前人工改变位置、轨迹索引、等待计数和世界时间步，
  reset后确认位置恢复、轨迹及里程身份保留、等待计数清零。
- 同一World连续直接reset两次，得到相同位置/电量/轨迹状态。
- 训练入口测试将 `World.reset_world()`替换为一旦调用就报错的探针，
  确认demo及OURS入口均未再调用它，同时EV位置、电量、需求和轨迹
  与构造结束时完全相同，初始观测/agent正常生成。
- v11、v12、v13、v14、v15环境适配器分别使用seed42验证，均0/300错配。
- OURS测试从实际 `candidate_cross_channel_v1.train` 的collector解析Engine，
  核对其使用的就是共享 `demo.world.World`。

结果文件：`before_tests.json`、`after_tests.json`，以及对应日志。

## 200步运行检查

运行 `smoke_check.py`：

- demo实际环境运行200步：EV沿轨迹前进，MCS执行Wait。
- OURS实际训练采集器运行200步：使用新初始化的cross-channel Actor，
  CPU greedy推理，未执行任何优化器更新，未读取或覆盖已有权重。
- 每条流均检查201次匹配入口（初始匹配+200步），未匹配EV的最大轨迹
  错配数均为0；已匹配EV前往充电点属于合法偏离，单独排除。
- 所有成功匹配EV的旧绕行量均未出现小于 `-1e-8 km` 的值。
- OURS采集1416个决策，奖励对账误差约 `3.55e-15`，
  收益对账误差约 `-1.82e-12`，均通过 `1e-8` 容差。
- Actor/Critic状态哈希在采集前后相同。

上述是运行和状态一致性检查，不是训练后模型的性能评测。
结果文件：`smoke_results.json`、`smoke_check.log`。

另外，现有 `test_local.PipelineTests.test_full_physics_parity` 的参照World
已同步使用构造后的初始状态，取消额外reset。XORSGCN和GCN两组各200步，
物理位置、电量、EV服务结果和业务指标一致性测试通过。
结果日志：`physics_parity.log`。

## 数据与协议边界

本次没有修改绕行距离公式、EV/MCS/FCS核心实现、MFCSCN独立物理副本、
轨迹数据集或历史实验结果。源码修改前备份位于 `before/`，包含修改前已有的
用户工作区改动；没有使用Git版本覆盖用户代码。

当前demo和OURS跳过了第二次电量采样，使用构造阶段筛选后的初始电量。
这与旧实验的reset重采样协议不同，不能将旧成功率、利润等直接视为新协议结果。
本次没有重新训练或重算历史结果。

已有训练配置中的源码哈希保留原样。旧checkpoint的精确续训/历史评测入口
如果检查源码一致性，会识别当前修改；本次没有更新历史指纹或绕过这些检查。
此前 `reset_track_audit_20261105/` 保存的是修复前证据，应按历史记录阅读。

## 复查命令

```bash
cd /srv/AI_projects/zyongjay/PPO_v10
.venv/bin/python -B demo/test_verify_world_reset.py
.venv/bin/python -B docs/reset_track_fix_20261105/smoke_check.py

cd experiments/local_outcome_v1
../../.venv/bin/python -B -m unittest test_local.PipelineTests.test_full_physics_parity
```
