# Leaderboard

A public, versioned leaderboard for interventional / counterfactual time-series
estimation on the DoTime suites. Anyone can submit via a reproducible
path; entries are seeded with the reference baselines below.

## Metrics

Lower RMSE / NMSE / MAE is better; higher direction accuracy (`dir_acc`) and R²
are better. `Oracle` (the true SCM counterfactual) is the upper bound on the
synthetic suites; intervention-unaware baselines (`Zero`, `Mean`, `AR1`,
`VAR-OLS`) are the naive lower references.

## Reference results (release scale)

Pooled RMSE ± bootstrap std (direction accuracy in parentheses) on the **full
frozen suites** — 10,800 / 9,999 / 9,999 / 100,000 episodes. These rows follow
the v1 protocol: the 1.0.0 suites, with direction accuracy on the sign of the
interventional level. Reproduce them with the `dotime-eval-reference` console
script (ships with the package), pinning both, e.g.
`dotime-eval-reference --suite dot-Continuous-v1 --version 1.0.0 --dir-target level`.
Since 0.2.0 the default direction target is `auto`, which scores the sign of the
effect on suites whose arms share their noise, and `dot-Identifiability-v1`
loads 1.2.0 by default. From 0.3.0 on `dot-RegimeSwitch-v1` loads 1.1.0 by
default. Its column below is version 1.0.0, in which every variable is
independent noise (see the erratum in `benchmarks.md`), and the reference rows
of 1.1.0 are in `results/reference/regime_v1_1/`. The backing JSONs (with 95% episode-cluster
bootstrap CIs) live under [`results/reference/`](https://github.com/thummd/dotime/tree/main/results/reference).

| Baseline | Identifiability | RegimeSwitch | Continuous | Generic |
|---|---|---|---|---|
| Oracle (upper bound) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) | 0.00 (1.00) |
| Zero | 0.72±0.02 (0.00) | 1.82±0.04 (0.00) | 2.75±0.61 (0.00) | 46.2±1.4 (0.00) |
| Mean (TrajMean) | 0.62±0.01 (0.67) | 1.84±0.03 (0.50) | 2.74±0.61 (0.50) | 46.6±1.4 (0.66) |
| AR1 | 0.74±0.02 (0.60) | 2.54±0.05 (0.49) | 3.40±0.67 (0.51) | 49.5±1.5 (0.62) |
| VAR-OLS | 0.66±0.01 (0.64) | 1.92±0.04 (0.50) | 3.50±0.56 (0.50) | 62.1±4.6 (0.65) |
| BackDoorOLS | 0.78±0.02 (0.65) | 1.84±0.03 (0.50) | 2.77±0.60 (0.53) | 46.6±1.4 (0.66) |
| IV2SLS | 0.88±0.06 (0.67) | 1.84±0.03 (0.50) | 2.76±0.60 (0.51) | 46.6±1.4 (0.66) |
| DoOverTimePFN (obs), see note | 0.67±0.01 (0.57) | 2.07±0.04 (0.51) | 2.97±0.70 (0.49) | 46.3±1.5 (0.62) |
| DoOverTimePFN (int) | 0.67±0.01 (0.66) | 1.99±0.04 (0.49) | 4.07±0.87 (0.51) | 48.2±1.4 (0.66) |

**Note: the two PFN rows do not test interventional training.** The observational
checkpoint `s9ho_all_obs` was trained on an all-zero target, so its row reflects a
defect of the training code. The paper withdraws the claim that the interventional
model beats an observational twin. In the pre-registered re-test, the interventional
model scored 0.007 lower in effect-sign accuracy than an ablation trained on the same
target with every intervention field withheld. The 95% confidence interval runs from
−0.012 to −0.001. It lies inside the registered equivalence margin of 0.02, so the
re-test establishes no practically meaningful advantage for either model. The record is in
[`results/reference/prereg_2026-09/`](https://github.com/thummd/dotime/tree/main/results/reference/prereg_2026-09).

Generic RMSE is on the raw (un-normalized) scale, hence the larger magnitudes.
The PFN rows use the general `s9ho_all_causal` / `s9ho_all_obs` checkpoints
(HF `thummd/do-over-time-pfn`) evaluated with `dotime-eval-pfn`
(interpolation causal-masking; observational mode zeroes the intervention
features). Per-baseline NMSE on Identifiability (the near-saturation figures cited in the paper) ships as `results/reference/nmse_identifiability.json`. Direction-accuracy standard errors are ≤ 0.01 on every full-suite row;
a constant prediction (Zero) has no sign and scores 0 by convention.

Foundation-model int-vs-obs comparisons (TabPFN, Chronos-2) are in
`results/reference/server/`. The structure-matched OSC/BTM gap sweeps across trajectory
lengths are in `results/reference/structure_matched/`. Their observational checkpoints
have the same defect. With retrained checkpoints, no structure shows a gap beyond two
standard errors at any length. These numbers are in
`results/reference/erratum/gap_tables_corrected.json`.

Per-tier and per-structure breakdowns are available in each submission JSON.

## Submitting

A submission is a JSON file conforming to the `ctp-submission/1` schema, produced
by the reproducible evaluator:

```bash
# a registered baseline
dotime-eval-submission --suite dot-Identifiability-v1 \
    --baseline VAR-OLS --out submission.json

# your own model (anything with predict(episode) -> Tensor)
dotime-eval-submission --suite dot-Identifiability-v1 \
    --model mypkg.models:MyModel --name MyModel --out submission.json
```

### Submission schema (`ctp-submission/1`)

```json
{
  "schema": "ctp-submission/1",
  "suite": "dot-Identifiability-v1",
  "model": "MyModel",
  "package_version": "0.1.2",
  "n_episodes": 10800,
  "n_queries": 10800,
  "dir_target": "effect",
  "dir_target_mode": "auto",
  "pairs_share_noise": true,
  "pooled":        {"rmse": 0.0, "mae": 0.0, "nmse": 0.0, "r2": 0.0,
                    "dir_acc": 0.0, "dir_n_valid": 3194, "dir_acc_se": 0.0,
                    "dir_acc_level": 0.0, "dir_n_valid_level": 8641, "dir_acc_se_level": 0.0,
                    "dir_acc_effect": 0.0, "dir_n_valid_effect": 3194, "dir_acc_se_effect": 0.0},
  "per_structure": {"back_door": {"rmse": 0.0, "...": 0.0}, "...": {}},
  "target_qa":     {"passed": true, "pooled": {"y_obs_level": {}, "...": {}}, "...": {}}
}
```

`target_qa` is the per-arm target report that the evaluator checked before
scoring (see "Target QA" in {doc}`benchmarks`). A submission whose report did not
pass was produced with `--target-qa warn` and is not comparable.

`dir_n_valid` counts the queries with a scoreable sign (near-zero targets,
`|y| < 0.1`, are excluded), and `dir_acc_se` is the binomial standard error
`sqrt(p(1-p)/dir_n_valid)` — exact here because the suites score one query per
episode, so there is no within-episode clustering. Both are emitted
automatically; a direction accuracy reported without its SE is not comparable
across submissions of different sizes.

Open a pull request adding your `submission.json` under `leaderboard/<suite>/`,
or submit through the project's leaderboard space.
