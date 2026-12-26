# Effect sign of the generating model's level forecast (December 2026)

The official effect-sign score compares `pred(v) - y_obs` with `y_true - y_obs`. The estimators in
the tables below forecast the level from the rows before the onset. Such a forecast cannot know the
noise in the factual level `y_obs`, so even the generating model misses some signs. This folder
measures how many.

The forecast is the expected level at the query under the intervention, given the full state before
the onset. Hidden variables are part of that state. `../oracle_2026-12` holds the expected effect of
the same model but not its expected level.

**Exploratory.** No prediction was registered for this score.

## Result

`dot-Identifiability-v1` 1.2.0, on the 4,356 episodes with an absolute effect of at least 0.1:

| Forecast | Effect sign | Contrast sign | Level RMSE |
|---|---|---|---|
| Generating model, the 256 draws of `../oracle_2026-12` | 0.839 | 0.990 | 0.330 |
| Generating model, 1,024 other draws | 0.840 | 0.989 | 0.330 |
| `NaiveOLS` | 0.773 | 0.862 | 0.685 |
| `do-SVAR` | 0.766 | 0.768 | 0.649 |
| `GraphRouter` | 0.741 | 0.750 | 0.720 |
| Generating model, expected effect counted twice | 0.923 | 0.990 | 0.873 |

The level RMSE covers these episodes only. The other records give it over all 12,150 episodes.

The effect sign by structure, with the lead of the generating model over `NaiveOLS` in percentage
points and its 95% interval:

| Structure | Scored | Generating model | `NaiveOLS` | `do-SVAR` | `GraphRouter` | Lead over `NaiveOLS` |
|---|---|---|---|---|---|---|
| `bi_variate` | 846 | 0.878 | 0.849 | 0.823 | 0.849 | +3.0 [+0.8, +5.0] |
| `back_door` | 789 | 0.849 | 0.788 | 0.776 | 0.810 | +6.1 [+3.5, +8.7] |
| `mediator` | 334 | 0.763 | 0.536 | 0.701 | 0.536 | +22.8 [+17.4, +28.1] |
| `front_door` | 371 | 0.763 | 0.698 | 0.663 | 0.720 | +6.5 [+2.4, +10.5] |
| `confounder_mediator` | 351 | 0.766 | 0.672 | 0.658 | 0.678 | +9.4 [+4.6, +14.2] |
| `instrumental_variable` | 837 | 0.867 | 0.812 | 0.798 | 0.613 | +5.5 [+3.1, +7.8] |
| `bow_graph` | 828 | 0.854 | 0.814 | 0.783 | 0.814 | +4.0 [+1.6, +6.4] |
| All | 4,356 | 0.839 | 0.773 | 0.766 | 0.741 | +6.5 [+5.5, +7.7] |

## How to read it

- **Quote two decimals.** The two sets of draws differ in the third one.
- **A reference and not a ceiling.** Two kinds of forecast score higher. An estimator may read the
  whole factual trajectory. If it returns the factual level at the query plus its own contrast, only
  the contrast counts, and the generating model reaches 0.990. A forecast that overstates the effect
  also scores higher. Counting the expected effect twice gives 0.923, but the level RMSE rises from
  0.330 to 0.873. Read the effect sign together with an error of the level or of the effect.
- **More information than an estimator has.** The generating model knows its mechanisms and the
  hidden variables. An estimator that sees only the released history knows less.

## Gates

The script writes nothing unless four checks pass:

- The shards of the suite have the md5 of the release.
- The realised levels of the rebuilt episodes equal the released ones.
- The expected effects equal those of `../oracle_2026-12` bit for bit, so the draws are the same.
- The scores of the three estimators equal those of `../contrast_sign_2026-12`.

## Files

| File | Contents |
|---|---|
| `scripts/oracle_level.py` | The analysis. Loader, scoring and bootstrap are imported from the other records |
| `oracle_level.json` | Every score, the paired differences with their intervals, and the seeds |
| `oracle_level.parquet` | Expected level of both arms for each scored episode and both sets of draws, joined by `scm_id` |

```bash
PYTHONPATH=src python results/reference/oracle_level_2026-12/scripts/oracle_level.py --workers 8
```

The run takes about 40 seconds and reads the suite from the cache of `dotime.benchmarks`.
