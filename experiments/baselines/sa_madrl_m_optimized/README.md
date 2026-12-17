# SA-MADRL-M-optimized

This sibling experiment preserves the shared TopK action space, fixed High/recharge rules,
no-prior raw MCS/EV/FCS attributes, corrected intention lifecycle, physical simulator and
`local_outcome_v1` ledger. It replaces the unstable one-pass 20-wide DQN with an annealed,
replay-based Double-DQN, soft target updates, clipped gradients and a permutation-equivariant
candidate-set dueling head. Three candidate-conditioned influence-mass scalars preserve the
population strength discarded by normalized mean fields. No auxiliary loss is used.

Formal defaults: 1500 episodes, seeds 42–1541, validation seeds 4000–4015, horizon 200,
gamma 0.99, replay 50000, batch 128, 64 updates per 8 episodes, Adam 0.001, epsilon
1.0 to 0.05 over 50000 interactions, target tau 0.005 and gradient norm 0.5.
