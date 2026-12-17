# XOR-Attention noprior＋几何辅助项 λ＝0.01

独立实现，默认结果目录为 `experiments/xor-attention/results/noprior_geometry/`。原版 XOR-Attention、正在训练的 `noprior_utility` 版本及已有 XORSGCN 实验不修改。

## 输入与模型

沿用 XOR-Attention 的两层符号路由、单头点积注意力、32维 B/U 通道拼接、距离打分 Actor 和集中式 Critic。MCS18/FCS10/EV13 中各自最后四项统计固定为零，不计算这些统计；保留其他原始特征、实际边、合法筛选和 TopK。

复用 `noprior_utility/runtime.py` 中的特征屏蔽和检查点 schema 工具，不使用该版本的 Utility 标签或损失。新检查点版本为 `xor_attention_noprior_signed_edge_geometry_v1`，不能直接续训 Utility 或其他旧版检查点。

Actor 增加可选 `graph_rows` 参数，从同一次图前向中返回所需图的节点表示；原始动作分数及网络参数数量保持一致。推理接口见本目录 `inference.py`，观测同样屏蔽四项统计。

## 几何损失

直接复用 `xorsgcn_edge_geometry_v1/eg_auxiliary.py`、`eg_ppo.py`、`eg_rollout.py` 的采样、损失、PPO 和 GAE。适配器只转换共享校验器要求的模型名称，实际模型与检查点仍记录 `xor_attention`。

使用 Actor 图编码器最终输出 `z=[B32 || U32]`：

\[
d_{ij}=\|\operatorname{normalize}(z_i)-\operatorname{normalize}(z_j)\|_2^2,
\]

\[
L_{\mathrm{edge}}=\tfrac12\left[
\operatorname{mean}_{(i,j)\in E^+}\max(0,d_{ij}-r_+)
+\operatorname{mean}_{(i,j)\in E^-}\max(0,r_--d_{ij})\right].
\]

无边与自环不参与；某种符号缺失时对应项为0，仍保留0.5系数。损失直接作用于 Actor 图编码器；不经过任务投影，Critic 不加几何损失。

\[
L_A=L_{\mathrm{PPO\ clip}}-0.01H(\pi)+0.01L_{\mathrm{edge}},
\qquad L_V=\tfrac12\operatorname{mean}(V-\hat R_{\mathrm{GAE}})^2.
\]

不计算 Utility Huber、候选排序或成功预测辅助项。环境奖励完整沿用 `local_outcome_v1`。

## 阈值和采样

默认固定使用已有 XORSGCN noprior 的阈值：

- 正边阈值 `r_+=0.8649337539449334`；
- 负边阈值 `r_-=1.0649337539449335`；
- 几何系数 `edge_coef=0.01`。

阈值来源为 `experiments/xorsgcn_edge_geometry_v1/results/noprior/config.json`，其 SHA256 写入新配置。该版本不重新校准；也不依据验证或固定测试成绩调整阈值。启动和续训校验参考配置及本次固定阈值记录。

每次更新最多均匀抽64张保存图，每类物理关系最多32条真实无向边。每图每个 PPO epoch 只由一个代表决策承担辅助贡献，以共享实现的 N/(G×minibatch_size) 权重保持图间等权；不重复计算逆向边。采样在本次更新的各 epoch 间固定。

## 训练入口

从项目根目录运行：

```bash
.venv/bin/python -u experiments/xor-attention/noprior_geometry/train.py --device cuda
```

默认1500 episode、种子42–1541，每轮200步；验证4000–4015，固定测试4100–4199不用于训练或验证。其他 PPO 参数沿用原版：8场景/更新、5 epochs、minibatch512/microbatch128、Actor/Critic学习率0.0003/0.0005、gamma0.99、GAE lambda0.95、clip0.2、entropy0.01、梯度裁剪0.5。

同版本续训：

```bash
.venv/bin/python -u experiments/xor-attention/noprior_geometry/train.py --device cuda \
  --resume experiments/xor-attention/results/noprior_geometry/checkpoints/latest_model.pt
```

本次仅实现与验证，未启动该版本的正式训练。

## 验证

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest discover \
  -s experiments/xor-attention/noprior_geometry -p test_variant.py -v
```

7项测试通过（17.275秒）：原网络参数和分数一致、单次图前向接口、固定阈值与配置校验、几何梯度到达注意力 Q/K 且不经过任务头/Critic、完整200步 reward/GAE/特征屏蔽一致、每图唯一辅助权重、λ=0 时与 PPO-only 精确一致、检查点/Actor-only推理，以及短训练与恢复训练。短验证结果存于自动清理的临时目录，不作为正式实验结果。
