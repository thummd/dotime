# Oracle reference of three frozen suites (December 2026)

How small can the error of an effect estimate get on a frozen suite? A forecast made
before the onset cannot know the noise that follows. Even the generating model therefore
misses the realised effect of an episode. This folder holds the estimate of that model,
one row per episode.

The oracle effect is the expected paired effect at the query, given the full latent state
before the onset. Hidden variables are part of that state. `dotime.oracle` rebuilds each
episode from its seed, draws 256 continuations of both arms with fresh noise that the two
arms share, and averages their difference at the query.

An estimator that sees only the released history has less information than the oracle, so
its expected squared error cannot be lower. In structures with hidden variables the gap
can be large even for the best estimator of that kind.

## Files

| File | Content |
|---|---|
| `<suite>-<version>.parquet` | One row per episode, joined to the suite by `scm_id` |
| `<suite>-<version>.json` | Provenance of the run and the errors per structure and per dose stratum |

| Column | Meaning |
|---|---|
| `scm_id`, `structure`, `kind` | Episode, its structure label and the suite family |
| `onset`, `query_row`, `query_target` | First intervened row, queried row and queried variable |
| `self_query`, `query_in_window` | The query reads the treatment itself, and the query lies inside the intervention window |
| `dose` | Do-value minus the pre-onset mean of the treatment, over its pre-onset standard deviation. Signed |
| `y_obs`, `y_int`, `tau` | Realised outcome of both arms and their difference |
| `oracle_effect`, `oracle_std`, `oracle_se` | Mean, standard deviation and standard error over the draws |
| `n_draws`, `n_dropped` | Draws used, and draws dropped for non-finite values |
| `replay_error`, `release_equal` | Largest gap when both arms are replayed with their realised noise, and whether the rebuilt episode equals the released row |

## Results

Errors are root mean squared errors (RMSE) on the episodes with a nonzero realised effect.
The anchor predicts no effect. Queries of the treatment itself are left out for
dot-Continuous-v1.

| Suite | Version | Absolute dose | Episodes | Anchor RMSE | Oracle RMSE | Ratio |
|---|---|---|---|---|---|---|
| dot-Identifiability-v1 | 1.2.0 | All | 7,152 | 0.641 | 0.120 | 0.19 |
| dot-Identifiability-v1 | 1.2.0 | Below 1 | 928 | 0.159 | 0.104 | 0.66 |
| dot-Identifiability-v1 | 1.2.0 | 1 to 3 | 1,763 | 0.288 | 0.119 | 0.41 |
| dot-Identifiability-v1 | 1.2.0 | Above 3 | 4,461 | 0.788 | 0.124 | 0.16 |
| dot-Identifiability-v1 | 1.1.0 | All | 5,165 | 0.674 | 0.121 | 0.18 |
| dot-Identifiability-v1 | 1.1.0 | Below 1 | 700 | 0.160 | 0.108 | 0.67 |
| dot-Identifiability-v1 | 1.1.0 | 1 to 3 | 1,275 | 0.281 | 0.117 | 0.41 |
| dot-Identifiability-v1 | 1.1.0 | Above 3 | 3,190 | 0.835 | 0.125 | 0.15 |
| dot-Continuous-v1 | 1.0.0 | All | 3,521 | 2.755 | 1.424 | 0.52 |
| dot-Continuous-v1 | 1.0.0 | Below 1 | 943 | 4.102 | 1.438 | 0.35 |
| dot-Continuous-v1 | 1.0.0 | 1 to 3 | 1,258 | 2.666 | 1.960 | 0.74 |
| dot-Continuous-v1 | 1.0.0 | Above 3 | 1,320 | 1.203 | 0.522 | 0.43 |

The oracle error on dot-Identifiability-v1 stays between 0.10 and 0.13 across the dose
strata, while the effect grows with the dose. A ratio to the anchor therefore falls with
the dose even for the generating model. Compare models across strata against the oracle
and not against a flat ratio.

All 32,949 rebuilt episodes equal their released rows, every replay gap is zero, and no
draw was dropped.

## Regenerate

```bash
python scripts/oracle_reference.py --suite dot-Identifiability-v1 --version 1.2.0 \
    --workers 12 --out output/oracle
```

A run takes about two minutes on 12 cores. The seed of the draws is 20261223, the default.
