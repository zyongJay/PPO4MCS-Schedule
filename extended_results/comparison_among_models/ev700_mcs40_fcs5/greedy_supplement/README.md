# Additional Greedy-gap comparison

EV=700, MCS=40, FCS=5; the same100 seeds4100–4199,200 steps,20min matching
window and unchanged physical/economic settings as the seven-policy job.
This is GreedyGapPolicy, not StaticPolicy and not a trained model.

Only the additional policy is evaluated; no original policy job is restarted.
Raw Greedy records go to `../models/Greedy-gap/`. Launch, logs, completion and
frozen source snapshots go to `../_run/greedy_gap/`.

After all original seven policies finish, the eight-policy summaries and
figures (including both Static and Greedy-gap) go to `../including_greedy/`.
Existing seven-policy tables/figures and all per-policy records are preserved.
MCS cost charts remain per-MCS; fleet totals and MCS/FCS profit components are
retained in tables. Shared collector, simulation, inference and the original
running job's source files are not edited by this supplement.
