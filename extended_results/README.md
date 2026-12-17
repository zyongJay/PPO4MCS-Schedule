# Extended evaluations, grouped by policy

## 后续扩展实验默认协议（2026-11-08）

按用户明确要求，后续扩展实验继续采用旧仿真环境和
`compared_models_checkpoints/manifest.json` 登记的旧模型权重。
旧环境独立恢复在 [legacy_environment](../legacy_environment/README.md)，
使用其中的 `evaluate.py` 入口，避免误导入当前已修复的环境源码。
实际位置口径和legacy绕行口径同时记录；所有新增运行单独保存。
既有修复环境的训练/评测结果保留，不会因此重测或改写。

## XOR-Attention Best880

[Model bundle](xor_attention_candidate_cross_channel/README.md) now uses
**candidate-cross-channel XOR-Attention Best880**, whose native fixed100
success is85.0187%. The canonical result directory is `xor_attention_candidate_cross_channel`;
the old alias has been removed; historical manifests retain their original paths. All Best800 expansion results and
derived plots are removed and replaced by fresh Best880 evaluations.

Grid:35 scale combinations (FCS5,MCS10–50,EV100–700) plus25 waiting-limit
combinations,100 fixed seeds4100–4199 each,200steps, CPU argmax. Progress and
completion records are in the model bundle. No training is performed.

## Static and Random

[Static](Static/README.md) and [Random](Random/README.md), including their
original results and archives, are unchanged. Initial physical scene hashes
are checked against the new Best880 results. Their reusable code remains in
[rule_baselines](rule_baselines/README.md).

## Mixed figures

[comparison_among_models](comparison_among_models/README.md) regenerates its
six figure pairs from fresh Best880 results and the unchanged rule results.
Stale mixed figures that contained Best800 are removed while the rerun is pending.
