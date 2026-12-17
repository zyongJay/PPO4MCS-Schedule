# Local Outcome v1 — implementation contract

## Auxiliary-only revision (2026-10-18)

The original contract below describes the preserved historical runs. New local
training defaults to `action_utility_v1`; no training is automatically launched.
Only the auxiliary labels/loss change. Actor/graph source and inference, physical
matching, rewards/credits, Critic targets/GAE and other hyperparameters stay fixed.

For each selected legal Low action, freeze
`utility_target=(same-Serve actual discounted MC return - saved rollout value)/R0`.
All signed ledger reward components and actual late-event timestamps enter the
existing MC return. `R0=1` is fixed, not a minibatch statistic; targets are not
clipped, refreshed by the current Critic, or replaced by normalized advantages.
Huber(delta=1) acts on the existing selected Actor raw policy logit with coefficient
`.1` (CLI name `success_coef` kept for compatibility). The old success output and
its parameter remain in the untouched Actor but are unused by this objective.
There is no rank loss, new head, candidate readout, or unchosen-action label.

At a completed finite episode, an open Serve has an observed finite return, not
an inferred EV failure. For incomplete fragments mask open-Serve utility labels.
Targets are stop-gradient. Actor gradients reach the graph; auxiliary loss must
not train the independent Critic. Microbatch errors divide by the same logical
minibatch observed-label count. Logs/config explicitly identify the new target
and Huber metric. Fresh output directories and source hashes prevent accidental
continuation/overwrite of the original Brier experiments. Historical/other
configs without `auxiliary_objective` retain `service_credit_brier_v1` behavior.

---

This is a fresh, independent experiment, NOT team_utility_v1/revision3.
Shared dependencies are simulator physics, canonical features/graph codec,
existing tested XOR/GCN graph encoders and fixed-High phase rules ONLY.
Own matching diagnostics, rewards, event/credit ledgers, rollout, PPO, models,
training/evaluation, checkpointing and detached launch/review code.

## Required end state

1. Implement the final agreed local reward without a shared team reward/value.
2. Audit all code, unit/integration mathematics, full physical parity,
   financial/routing/label accounting, PPO dropout/replay/microbatch consistency,
   GPU/checkpoint/actual entry before starting long jobs.
3. Fresh XORSGCN and GCN each3500 CUDA episodes, detached from chat/terminal.
4. Verify completion from ordered logs,3500 metadata/optimizer/state integrity,
   source snapshots, figures, business/credit tests and learning evidence.
   Launching workers or a completed marker alone does not satisfy the goal.

## Reward

Low reward per routed decision:
`.75*(service_credit -1.5*failure_credit + .15*(order_margin_delta-operating_cost)/40) + .25*wait + safety`.
Service credit retains `.2*participation + .8*positive_marginal_service`.
Participation requires an actual successful service with an active Low source;
it is a disclosed learning auxiliary, not a claim of exact causal contribution.
Both providers enter business and matching comparisons. Autonomous FCS successes
with no demonstrated Low influence do not receive fabricated agent ownership.

For each actual selected MCS, compare its feasible bipartite component's actual
matching with a matching that removes its resource. Include all affected EVs and
FCS slots, not merely whether this MCS's EV can be reassigned. Immediate gains
are discounted by deadline/energy/future supply estimates in the branch where
the EV is unserved. Estimated losses to alternative-only EVs offset gains.
Projection must reserve resources allocated in each hypothetical matching.
This is a resource contribution proxy, not exact action-vs-Stay causality or
full-episode counterfactual truth. Future risk is explicitly heuristic.
Every component/projection is read-only and cannot change actual assignments.

Order margins use exact current simulator booking convention: MCS EV revenue
minus RC-price service+meeting energy, FCS EV margin at PG-price. No FCS->MCS
sales. Actual dispatch/recharge movement charged once, excluding service travel
already booked. Profit deltas are signed, not max(0,..) or positive-only clipped.
Actual cash KPIs and hypothetical margin differences remain separate ledgers.
Recharge mobility uses the most recent controllable Low chain as an explicit
attribution convention; before any Low decision it remains unassigned KPI cost.

Failure occurs only on a real EV failure, uses history12/decay.92, formal hard
constraints (including return reserve), and a bounded normalized responsibility
budget. Fixed-High-only causes aren't silently assigned to arbitrary Low.
Active voluntary wait retains old nonspatial .03/.05-streak feedback; forced
wait0. Safety penalty2 once only when directly caused by a Low action.

## Training

One local Critic, independent Actor/Critic encoders. Raw18/10/13; XOR32+32=64,
GCN32->104->64; metric task32; remaining time visible to Actor; no future labels
as features. Same task heads/training configs for graphs. No dropout/TF32.
Local gamma.99, lambda.95 per decision boundary; GAE only within a Serve;
true finite200 terminal bootstrap0. Late attributed costs/failures use ACTUAL
event timestamp, even after the original Serve closed.
Persistent auxiliary coefficient.1. Labels are clipped discounted future
positive service credit within the same Serve (never past events); multiple
events supported. Closed no-credit Serve0, unresolved endpoint without known
credit censored. Selected actions only; no unchosen negatives/rank loss.

8episodes/update,5epochs,512 logical/128 microbatch, LR3e-4/5e-4, clip.2,
entropy.01, maxgrad.5, CPU graph once/step, appendCSV, cache release10updates.
Six panels Actor/Critic loss, actual local reward/MCS, global success/resolved,
EV delay, global operating net profit. Extra credit/provider/constraint/cost and
auxiliary diagnostics in CSV; no per-forward graph diagnostic overhead.
Train42..3541; tuning4000..4015; final6000+ remains unused until frozen final
evaluation.3500 formal runs start fresh, preserve all old experiments/results.
