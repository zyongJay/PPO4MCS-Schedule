# Candidate cross-channel interaction v1

Independent extension of `candidate_supply_demand_v1`. Only the Actor decoder
changes. Training is NOT automatically launched by importing/testing this code.

## Computation

- Read second-layer MCS/EV B/U states,32d per channel.
- Demand pair: MCS_B / EV_U. Supply pair: MCS_U / EV_B.
- Each branch has independent MCS32→32 SiLU and EV32→32 SiLU projections.
- Concatenate `[left,right,left*right,abs(left-right)]`,128d; compress128→32 SiLU.
- Append both32d results to the unchanged legacy266d Actor inputs.
- Scorer330→64→32→1. No auxiliary head, distance loss, teacher or extra lambda.
- Reuse original two Stay tokens. Zero new features for padding; the original
  external legal-action mask is unchanged.

The two original XOR attention layers, separate self branches, raw optimized
features/counts, candidate sets, first-layer supply/demand queries/pooling,
full5d context, Critic, local_outcome_v1, PPO-only loss and six plots are unchanged.
Only one Actor graph pass is performed, vectorized over all candidates. No
extra simulator calls, graph diagnostics or candidate-label generation.

Existing weights, including the first266 scorer input columns and its bias,
match the seed-matched control at initialization. New modules and64 additional
input columns are randomly initialized in a separate deterministic CPU RNG
stream; new columns are NONZERO and trainable immediately. Existing outer RNG
state is preserved. Initial action probabilities are not promised identical,
because the newly enabled interactions contribute to scores.

The names demand/supply encode a path-role inductive bias, not guaranteed pure
physical variables. Neither product nor absolute difference is a prescribed
utility or metric constraint. This experiment does not guarantee XOR will beat
a properly matched product-routing control.

## Isolation and outputs

- Model: `xor_attention_candidate_cross_channel`.
- Version: `candidate_cross_channel_v1_withprior_ppo_only`.
- Result root: `experiments/candidate_cross_channel_v1/results/xor_attention/`.
- Checkpoints: `results/xor_attention/checkpoints/`.
- Logs/config/six-panel curves: same result root.
- Historical weights/checkpoints cannot be resumed as this new model.
- Existing experiments/source fingerprints are not edited.

Fresh defaults match the control:1500episodes,seed42,200steps,8episodes/update,
5epochs,batch512/micro128,actor_lr3e-4,critic_lr5e-4,gamma.99,GAE.95,
clip.2,entropy.01,gradnorm.5,validation16seeds4000..4015 every80episodes,
checkpoint40. Test4100..4199 and6000..6199 stay reserved. Compact shared-graph
buffer, append logs, per10-update CUDA cleanup and numeric replay checks are
the existing accelerated implementations, not reimplemented here.

From repository root:

```bash
.venv/bin/python -m unittest experiments.candidate_cross_channel_v1.test_interactions -v
.venv/bin/python -u -m experiments.candidate_cross_channel_v1.train --device cuda --episodes 1500
.venv/bin/python -m experiments.candidate_cross_channel_v1.launch --episodes 1500
```

The second command is a foreground training command, not a detached launcher.
The third command starts one detached GPU user service, refuses existing run
artifacts, and never operates other processes. Use either training command,
not both. No formal run is started as part of implementation verification. Entry-point
integration tests use small CPU-only temporary runs; their weights are never
reused for formal training.
