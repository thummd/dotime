# Zero-shot transfer probes (paper §7.1)

Per-seed evaluation JSONs for the representativeness/transfer results reported in
the paper's Representativeness section — a synthetic-trained Do-Over-Time-PFN
applied zero-shot to two real interventional systems:

- `chamber_*_rpm_in.json` — CausalChamber wind-tunnel (`wt_intake_impulse_v1`),
  predicting `rpm_in` under an intake impulse, 5 training seeds (linear mechanism).
- `warfarin_*.json` — Warfarin plasma-concentration / PD trajectories, 5 seeds.
- `transfer_multiseed_aggregate.json` — across-seed mean ± std for every row.

Headline (linear, from the aggregate): chamber `rpm_in` RMSE 660.8 vs. naive
last-value 1264.8 (+47.8% ± 0.3% lift over 5 seeds), per-episode Pearson
r = 0.12 ± 0.17; Warfarin concentration Pearson r = 0.49 ± 0.69 (4/5 seeds in
[0.72, 0.89], one seed at −0.87).

## Two controls (December 2026)

`scripts/input_controls.py` asks what a trivial forecast reaches on the same episodes. The
result is in `input_controls.json`. The script reads the raw public data, which are not in this
repository. It stops if they do not reproduce the stored baseline error.

- **Wind tunnel.** The model reads the 50 rows before an impulse. The mean of these rows has an
  RMSE of 660.1, a lift of 47.8% over the last value, and lies 11.3% below the true level. The
  model has 660.8, 47.8% and 11.5%. The published lift therefore measures the weak last-value
  baseline. It is no evidence that the model uses the impulse.
- **Warfarin.** The score is a correlation over time within a subject. A falling straight line
  reaches a mean of 0.88 and is positive for all 32 subjects. The best training seed reaches
  0.89. Concentrations fall after the absorption phase, so a high correlation shows the direction
  of the decay and little more.

Provenance: produced by the FMSD/continuous-time line (companion work
thumm2026towards); the full transfer pipeline lives in that codebase. These JSONs
are copied here so the §7.1 numbers are reproducible from a released artifact.
