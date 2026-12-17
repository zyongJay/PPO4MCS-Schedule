# optimized XORSGCN：32 维通道与完整维度流

## 配置

原始节点特征保持 MCS 18、FCS 10、EV 13 维；节点编码、B/U 单通道、Actor 任务空间统一为 32 维。
仍为两层 XOR 均值路由、独立 W_B/W_U，末端拼接输出 64 维。
Actor/Critic 各自具有独立的图编码器，结构相同但不共享参数。
Critic 价值头保持 128 维；reward、loss 定义、两层跳数、TopK=10、dropout 策略及加速/显存管理不改。

## 原始节点 → 图编码

省略 batch 维；固定 10 MCS、5 FCS、300 EV，共 315 节点。

```text
MCS [10,18]  → 独立类型 MLP 18→32→32 → [10,32]
FCS [5,10]   → 独立类型 MLP 10→32→32 → [5,32]
EV  [300,13] → 独立类型 MLP 13→32→32 → [300,32]
                         按节点轴拼接
                            [315,32]
                                 ↓
第一层：每个通道 concat(邻居均值32, 自身32) → 64→32
               B¹ [315,32]，U¹ [315,32]
                                 ↓
第二层：B² ← concat(mean_+(U¹), mean_-(B¹), B¹) → 96→32
        U² ← concat(mean_+(B¹), mean_-(U¹), U¹) → 96→32
               B² [315,32]，U² [315,32]
                                 ↓
                  特征轴拼接 [B² || U²]
                            [315,64]
```

输入 MLP 仍为 Linear→LayerNorm→SiLU→Linear→LayerNorm→SiLU。
每层路由更新仍为无 bias 的 Linear→SiLU，不新增注意力、门控或层间通道融合。

## Actor 读取

```text
当前 MCS 嵌入64 → 独立投影64→32 → L2 normalize → q[32]
各候选 EV 嵌入64 → 独立投影64→32 → L2 normalize → k[K,32]
                                      ↓
                         D[K] = sum((q-k)^2)

候选关系字段[K,3]（is_stay、distance_ratio、energy_margin）
                     → MLP 3→32→1 → 关系偏置[K]

logits[K] = -D[K]/temperature + 关系偏置[K]
                     → 合法动作 mask → Categorical 概率[K]
```

K=10，包含 Stay 与最多 9 个 quasi EV；未满位置由 mask 屏蔽。
Stay 没有 EV 嵌入，使用当前 MCS 的 64 维嵌入，经 64→1 和 `4*sigmoid` 得到独立距离。
Lsuccess 仍使用同一距离 `success_bias - success_distance_scale*D`，其输出每个候选 1 个标量。
归一化距离范围仍为 [0,4]，不因升维修改 temperature、success_distance_scale 或损失系数。

## Critic 读取

```text
自己的 MCS 嵌入64 ───────────────────────────────────────┐
候选 EV 嵌入64 ──────────────────────────────────────────┤
关系字段3 → MLP 3→64→64 → 关系嵌入64 ────────────────────┘
                          按特征轴拼接：每候选192
                                      ↓
                         候选 MLP 192→64→64
                                      ↓
                        按合法候选 mask 聚合
                     mean[64]           max[64]

全局状态20 + 自己的 MCS 嵌入64 + mean64 + max64
                         = 212维
                            ↓
                  212→128→128→1
                         V(s)标量
```

FCS 不被 Actor/Critic 直接作为动作候选读取，但其信息通过图传播进入 MCS 和 EV 表示。
上述 Actor/Critic 流分别使用各自的图编码结果，而不是一份共享的神经嵌入。

## 入口和兼容

- `demo/train_v15_xorsgcn.py` 新训练默认 optimized + 32 维；可通过 `--graph-hidden-dim` 显式选择。
- 不带参数的历史 Python API 仍默认 legacy + 10 维；`node_features='optimized'` 默认 32 维。
- `from_checkpoint()` 和 CLI 续训按 checkpoint 自动恢复实际宽度，旧的 10 维模型不会被强行加宽。
- 不允许用 10 维 checkpoint 直接续训成 32 维；需要从头训练。
- 默认新结果目录：`training_results_v15_xorsgcn_features_v2_d32`，不覆盖旧结果。
- 实际正式重训按用户要求采用以下布局（不覆盖旧文件）：显式指定
  `--output-dir /srv/AI_projects/zyongjay/PPO_v10/training_results_v15_xorsgcn`
  `--checkpoint-dir /srv/AI_projects/zyongjay/PPO_v10/training_results_v15_xorsgcn/32dim`
  `--artifact-suffix _32dim`。
  因而 checkpoint 使用子目录中的原标准名称，父目录中保存
  `training_log_32dim.csv`、`training_config_32dim.json`、`convergence_curves_32dim.png`；
  终端输出重定向到 `train_32dim.log`。原来的无后缀文件保持不变。
- 参数记录包括 graph_input_dim=32、graph_hidden_dim=32、graph_output_dim=64、actor_task_dim=32。
- Actor 参数 19,587，Critic 参数 80,801，总计 100,388（默认 Critic hidden=128、global dim=20）。

配套 fresh GCN 已同步相同原始特征、32 维输入、64 维输出和 32 维任务投影；使用 104 维传播中间层匹配参数预算。详见 [GCN 32 维对照](gcn_width32.md)。

维度验证使用人工图完成：前向形状、B/U 两层反向梯度、掩码概率、checkpoint 新旧宽度恢复，以及 CLI 配置隔离；不运行仿真或正式训练。
