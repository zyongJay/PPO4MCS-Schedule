# Frozen comparison checkpoints

These are byte-identical copies of the exact checkpoints used in the user's
listed historical100-scene results (seeds4100–4199,200steps, greedy inference).
They are not automatically all best or all latest: selection follows the
specified success rate. No retraining or new evaluation is performed here.
Full source paths, SHA256, aliases and result directories are in `manifest.json`.
Original training files and the running XORSGAT result directory are untouched.

| Display name | Copied checkpoint | Historical success | Native identity |
|---|---|---:|---|
| XORSGAT (OURS) | `XORSGAT_best_ep880.pt` |85.0187%|candidate cross-channel XOR-Attention|
| gat-mappo | `gat-mappo_latest_ep1500.pt` |84.1219%|GAT-MAPPO|
| handcrafted(4prior) | `handcrafted_4prior_latest_ep1500.pt` |83.4744%|nodeonly_original_features, four neighborhood statistics|
| MFCSCN | `MFCSCN_best_ep1360.pt` |78.8355%|MFCSCN-inspired / Forecast-MAPPO|
| sa-madrl-m | `sa-madrl-m_latest_ep1500.pt` |80.9555%|SA-MADRL-M-optimized|
| gat-d3qn-original | `gat-d3qn-original_latest_ep1500.pt` |77.3220%|GAT-D3QN-original|

MFCSCN also needs `MFCSCN_forecaster/`: `lightgbm.txt`, `metadata.json`, and
`completed.json` are copied from the exact trained predictor with hash checks.
The repository's corresponding native implementation is still required to
load each checkpoint; the files are not converted to a common model format.

Naming caveat:83.4744% is NOT the separate `experiments/baselines/handcrafted`
experiment (latest83.7756%, best83.6402%).80.9555% belongs to the optimized
SA-MADRL-M implementation, not the other variants. Preserve these mappings
when selecting loaders for future comparison experiments.

Sibling result directories are reserved under the user-facing model names.
`Greedy-gap/` has no checkpoint;75.56% is the user-provided reference figure.
XORSGAT uses its canonical `../xor_attention_candidate_cross_channel/` bundle;
no duplicate XORSGAT result directory is created.
