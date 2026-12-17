# EV600/700 rule-baseline supplements

Add10 cells for each policy: FCS5, MCS10/20/30/40/50, EV600/700;100 seeds4100–4199,
200steps each. These wrappers reuse the original rule functions and change only
their CLI accepted sizes and process-local plot range. The live50-cell runner's
six source files are not edited; its frozen source hashes remain valid.

The coordinator is model-local at
`../../xor_attention_candidate_cross_channel/ev_extension/run.py`. It first
finishes the10 RL cells to provide reference initial hashes, and waits for the
original50-cell rule suite to finish before these20 extra cells. This prevents
the old plotter from overwriting new seven-point PNG/SVG figures. Every new
rule scene is paired against the same-size RL initial physical state.

Results go into ../Static/ and ../Random/ at the extended_results level,
with the same `result_5_<MCS>_<EV>` naming, metrics and individual/summary CSVs.
Afterward each policy has35 cells/3500 scenarios. The coordinator records
overall supplement completion both here and in the model's ev_extension folder.
