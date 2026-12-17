# Sign-product routing, same candidate supply-demand readout

Route-only control of the completedXOR experiment in`../results/xor_attention`.
No old model weights are used for fresh training.

First layer is unchanged. Second layer in BOTH Actor and Critic:

- B = SiLU(W_B[attention_positive(B1), attention_negative(U1), B1]).
- U = SiLU(W_U[attention_positive(U1), attention_negative(B1), U1]).
- Output-channel query; routed source-channel key AND value. All current Q/K,
  W_B/W_U modules are rebound without reinitialization or RNG consumption.

Everything else is reused unchanged: optimized18/10/13 raw nodes with4counts
enabled, same9signed relations/topology,2layers/32d channels/16d attention,
candidate-conditioned first-layer demand/supply summaries and266→64→32→1
Actor, complete5context fields, native Critic, local_outcome_v1, PPO-only(lambda0),
numeric replay verifier, compact shared graph storage, append logs, cache
cleanup every10updates and the existing6training plots.

Default: fresh1500episodes,seed42,max_steps200,episodes_per_update8,epochs5,
minibatch512/microbatch128,learning rates3e-4/5e-4,gamma.99,GAE.95,clip.2,
entropy.01; validation every80episodes on4000..4015, checkpoints every40.
Reserved test4100..4199 and6000..6199 are excluded. Actor48645/Critic82721
parameters, all corresponding initial tensors and RNG must match theXOR run.
Best selection remains within0.1pp success then net profit; Latest1500 is primary.

Code is isolated in this subdirectory so the frozenXOR source hashes do not
change. Output: `experiments/candidate_supply_demand_v1/results/product_attention/`.

From repository root:

```bash
.venv/bin/python -m unittest experiments.candidate_supply_demand_v1.product_attention.test_product -v
.venv/bin/python experiments/candidate_supply_demand_v1/product_attention/train.py --device cuda --episodes 1500
.venv/bin/python -m experiments.candidate_supply_demand_v1.product_attention.launch
```

Use foreground train OR detached launch, not both. launch.py creates one user
systemd service (continues after Codex closes), refuses existing outputs,
records launch identity and appends `results/product_attention.stdout.log`.
It never stops/modifies other processes or starts automatic follow-ups/tests.
The existing old-readout product experiment is not used as this control.
