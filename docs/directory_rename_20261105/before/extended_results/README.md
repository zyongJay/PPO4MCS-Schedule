# Extended evaluations, grouped by policy

## XOR-Attention Best880

[Model bundle](xor_attention_candidate_supply_demand/README.md) now uses
**candidate-cross-channel XOR-Attention Best880**, whose native fixed100
success is85.0187%. The older directory name is kept for link compatibility;
it does not indicate the old Best800 model. All Best800 expansion results and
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
