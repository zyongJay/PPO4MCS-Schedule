# XOR-Attention / local_outcome_v1 / PPO-only

独立实验目录。只将当前两层XORSGCN中的符号邻域均值替换为单头缩放点积注意力；不修改历史模型，不启用geometry、candidate-rank或utility辅助项。2026-10-25完成再次静态路由审查及测试后，已按用户要求开启1500轮GPU正式训练。

## 聚合定义

目标特征X、路由允许读取的源特征Y：

```
score(i,j) = dot(Q X_i, K Y_j) / sqrt(16)
alpha(i,j) = softmax_j(score(i,j)), j属于当前符号邻域
A_sign(X,Y)_i = sum_j alpha(i,j) * Y_j
```

每层独立一套Q/K，在同层所有节点类型、符号和B/U路由间共享；Q/K为32→16无偏置映射，value保持原32维，不另加V。
softmax按“图、目标节点、符号、路由”分别计算，同符号不同来源类型合并归一化，不按九种关系分别归一化。

```
第一层:
B1_i = SiLU(W_B1 [ A_+(H0,H0)_i || H0_i ])
U1_i = SiLU(W_U1 [ A_-(H0,H0)_i || H0_i ])

第二层:
B2_i = SiLU(W_B2 [ A_+(B1,U1)_i || A_-(B1,B1)_i || B1_i ])
U2_i = SiLU(W_U2 [ A_+(U1,B1)_i || A_-(U1,U1)_i || U1_i ])

输出: concat(B2,U2), 64维。
```

保持原始节点特征、三种节点的独立输入编码器、边拓扑与符号、独立W_B/W_U、两跳传播、单独self拼接及Actor/Critic读取和打分方式不变。
无新增自环、关系专属映射、门控、残差FFN或dropout。空邻域消息为零，保留self项；正负边均为非负注意力权重，负号不表示消息数值乘负一。

### 初始化及参数

- 仅Q置零，K使用Xavier初始化，使初始权重严格均匀（数值舍入容差内退化为原均值模型）。
- 不同时将Q/K都置零：Q在第一步即可学习，K在Q更新后获得梯度。
- 新Q/K初始化不推进公共CPU随机数流，共享输入编码器、W_B/W_U、Actor/Critic头与相同seed的均值XOR模型完全相同。
- 每层增加1024参数，每个编码器增加2048；Actor、Critic各自独立，合计增加4096。
- 当前Actor21668参数，Critic82721参数。

原始特征维度为MCS18/FCS10/EV13，经独立MLP到32；两层后每通道32、拼接64。Actor中MCS64加剩余时间1维→65→32，EV64→32；距离打分及关系偏置维持原实现。Critic结构不变，仅编码器改为注意力版。

## 文件

- `xa_encoder.py`：稀疏segment softmax、XOR路由及编码器。
- `xa_model.py`：原Actor/Critic头、独立模型版本 `xor_attention_v1`。
- `xa_rollout.py`、`xa_ppo.py`：复用无辅助标签的加速PPO-only流程。
- `train.py`：独立训练、验证、选优、保存、追加日志及严格续训检查。
- `test_xor_attention.py`：公式、梯度、初始化、PPO和训练/续训测试。

## 训练配置

默认seed42、1500轮、每轮200步、每8轮更新、5个PPO epochs、逻辑batch512、microbatch128；Actor学习率3e-4，Critic5e-4，gamma0.99、GAE0.95、clip0.2、熵系数0.01、梯度裁剪0.5。训练按概率采样，验证argmax。沿用原固定High策略与local_outcome_v1 reward，辅助目标none、辅助系数0。

保留一张全局图供同一步多个MCS共享存储、无辅助标签/旧reward生成、图诊断关闭、CSV/JSONL追加写入、每10个update清理CUDA缓存；不调整原曲线绘制频率。
六幅曲线仍为Actor总loss、Critic半MSE、Reward/MCS、EV成功率、EV延迟、MCS+FCS净收益。
验证每80轮在4000—4015进行；成功率容差0.1个百分点后比较净收益选best。默认训练种子42—1541与验证种子不重叠。

正式训练命令（已通过后台服务启动；以下命令本身是前台运行，不要重复启动）：

```bash
cd /srv/AI_projects/zyongjay/PPO_v10
.venv/bin/python -u experiments/xor-attention/train.py --device cuda --episodes 1500
```

默认输出 `experiments/xor-attention/results/formal/`，checkpoint位于其 `checkpoints/`，曲线 `convergence_curves.png`。若后续需要多组实验，用 `--output-dir` 在本目录内部另设子目录。

后台服务 `ppo-xor-attention-1500-20261025.service`，启动PID146474；日志 `results/formal.stdout.log`。关闭Codex不影响训练，完成1500轮正常保存并退出；仅操作本实验进程。

续训示例（运行中的训练不可重复启动）：

```bash
.venv/bin/python -u experiments/xor-attention/train.py --device cuda --episodes 2000 --resume /srv/AI_projects/zyongjay/PPO_v10/experiments/xor-attention/results/formal/checkpoints/latest_model.pt
```

新训练拒绝覆盖非空结果；续训恢复模型、优化器、随机数状态和best选择记录，并校验源码、dataset、连续训练CSV及update与checkpoint一致。除总轮数外不能修改已保存配置。

## 验证

```bash
.venv/bin/python -m unittest discover -s experiments/xor-attention -p test_xor_attention.py -v
```

验证记录见 `VERIFICATION.md`。短验证权重和曲线仅生成于临时目录，没有占用正式结果目录。

## Latest1500固定场景评估

训练已完整结束1500轮，best为560轮，latest为1500轮。2026-10-25按用户要求启动latest的200固定场景GPU评估：种子4000—4199、argmax、200步、原local_outcome_v1 reward，无训练及辅助标签。排除训练验证种子4000—4015后，另列184场景结果。

入口 `evaluation/evaluate_latest200.py`，后台服务 `ppo-xor-attention-latest200-20261025.service`。输出 `results/evaluation_latest1500_seeds4000_4199_20261025/`，日志为同名 `.stdout.log`，结束后生成 `REPORT.md`、逐场景指标、每车reward分解、汇总及配对95%区间。

新增XOR-Attention行是本次重新测试；另8款对照行复用此前200场景GPU结果，不重跑、不改写历史原始记录。启动前已确认数据、reward及所有公共训练/环境源码哈希一致，结束时逐场景核对初始图哈希。关闭Codex不影响后台测试，以输出目录 `completed.json` 为完成标志。

### 扩展至300场景

按用户要求仅对同一latest1500补测种子4200—4299的100场景，与原4000—4199的200场景合并；旧结果不改写。入口 `evaluation/extend_latest300.py`，服务 `ppo-xor-attention-extend300-20261025.service`，输出 `results/evaluation_latest1500_seeds4000_4299_20261025/`，日志为同名 `.stdout.log`。

新100场景原始数据位于该输出 `xor_attention_latest/`，合并300场景数据位于 `combined_300/xor_attention_latest/`。结束后分别汇总旧200、新100、全部300及排除验证场景后的284。校验原文件/模型哈希不变、场景无重复及每车reward账本一致。原始 `episode` 为各批内部索引，合并时以唯一 `scenario_seed` 为场景ID。

其他对照模型本次不补跑，因此300场景均值不能直接与其旧200场景均值作为配对对比；若要比较全部300场景，需要另补齐相同100场景。

## noprior Geometry/Utility固定100场景评估（2026-10-28）

两款noprior已完成1500轮；本次使用各自latest1500，Geometry系数0.01、Utility系数0.1。预留测试种子4100—4199（与两款训练及验证均不重叠），每场景200步，GPU Actor-only argmax；三种节点末四个邻域计数保持屏蔽。正式场景不计算reward、Critic或辅助loss，不更新模型。

入口 `evaluation/evaluate_noprior_fixed100.py`，两隔离子进程并行；后台服务 `ppo-xor-attention-noprior-latest100-20261028.service`。输出 `results/evaluation_noprior_latest_seeds4100_4199_20261028/`，日志为同名 `.stdout.log`，按 `geometry/` 和 `utility/` 保存原始场景记录。最终生成统一REPORT、均值/场景标准差、配对95%区间及completed标记。

业务指标包括成功率、净收益、EV匹配前等待、MCS/FCS累计空闲、MCS实际移动总成本和净收益分项。成本沿用既有扩展统计口径，不重复从净收益扣除。启动前两款均已通过首个完整200步CPU检查：输入、动作及物理状态与训练引擎逐步一致；正式GPU worker还会再次执行该检查。reward仅在一致性诊断的参考训练引擎中计算，不在100个正式场景中计算。
