# XOR-Attention：四项统计置零＋Utility

本版本复用上级目录的 XOR 路由、两层注意力编码器、Actor/Critic、固定补电策略、合法动作及 TopK。原版代码、`results/formal` 的训练结果与检查点保持原样。

训练入口为本目录 `train.py`，默认输出到 `experiments/xor-attention/results/noprior_utility/`。本次完成实现与验证，尚未启动正式训练。

## 输入

MCS 的 `[14:18]`、FCS 的 `[6:10]`、EV 的 `[9:13]` 全部固定为零，分别对应邻域 quasi 数、IEV 数、可用 MCS 数及 FCS 可用槽位总数。不计算这四项统计；保留维度、实际正负边及其他节点特征。原始维度仍为 MCS18/FCS10/EV13，注意力输出仍为64维。

屏蔽在观测构造阶段生效，训练 rollout、验证、Actor/Critic 与 PPO 回放均采用相同输入。`inference.py` 提供独立屏蔽观测和 Actor-only 加载接口。版本标识为 `xor_attention_noprior_action_utility_v1`，旧检查点不能作为该版本直接续训。

## 奖励与损失

奖励完整沿用 `local_outcome_v1`，不添加新的环境奖励项。Utility 直接复用 `local_outcome_v1/lo_rollout.py`、`lo_auxiliary.py` 和 `lo_ppo.py` 的 `action_utility_v1` 实现：

\[
u_i=\frac{G^{\mathrm{MC}}_{i,\mathrm{same\ Serve}}-V^{\mathrm{old}}_i}{\mathrm{utility\_scale}},
\qquad
L_U=\operatorname{mean}_{i\in\mathrm{observed}}
\operatorname{Huber}_{\delta}(\ell_i(a_i),\operatorname{stopgrad}(u_i)).
\]

`G` 使用全部实际局部奖励及真实时间间隔的折扣，按同一 MCS、同一 Serve 计算；不使用 GAE target 代替 MC。只监督执行过的合法动作原始 logit；标签在 rollout 后固定，Utility 不训练旧 success 输出，也不引入新预测头。已闭合 Serve 或完整有限场景的标签有效；未完成的开放 Serve 标签屏蔽。

\[
L_A=L_{\mathrm{PPO\ clip}}-\beta H(\pi)+0.1L_U,
\qquad
L_V=\tfrac12\operatorname{mean}(V-\hat R_{\mathrm{GAE}})^2.
\]

默认 `utility_scale=1`、Huber `delta=1`、系数0.1。系数沿用历史配置字段 `success_coef`，也可使用 CLI 别名 `--utility-coef`。不加入几何、排序或成功预测辅助损失。

## 训练与推理

从项目根目录运行：

```bash
.venv/bin/python -u experiments/xor-attention/noprior_utility/train.py --device cuda
```

默认1500 episode，训练种子42–1541，验证4000–4015，保留固定测试种子4100–4199。其余 PPO 参数沿用原版：8场景/更新、5 epochs、minibatch512/microbatch128、Actor/Critic学习率0.0003/0.0005、gamma0.99、GAE lambda0.95、clip0.2、entropy0.01、梯度裁剪0.5。

恢复同版本训练：

```bash
.venv/bin/python -u experiments/xor-attention/noprior_utility/train.py \
  --device cuda --resume experiments/xor-attention/results/noprior_utility/checkpoints/latest_model.pt
```

Python 模块名含连字符，推理时可通过 `importlib` 使用：

```python
import importlib
module = importlib.import_module('experiments.xor-attention.noprior_utility.inference')
policy, metadata = module.InferenceAgent.load(checkpoint, device='cpu')
engine = module.InferenceEngine(seed=4100, horizon=200)
while not engine.execute(engine.prepare(policy)):
    pass
```

## 验证

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest discover \
  -s experiments/xor-attention/noprior_utility -p test_variant.py -v
```

7项测试已通过，覆盖全部节点类型置零且边不变、初始网络参数一致、完整200步观测/动作/物理状态/奖励账本一致、Utility标签与梯度、真实rollout/PPO、检查点及优化器恢复、Actor-only输入和训练入口续训。
