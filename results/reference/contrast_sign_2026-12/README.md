# Sign of an estimator's own contrast (December 2026)

The official effect-sign score compares `pred(v) - y_obs` with `y_true - y_obs`. The reference
estimators predict a level from the rows before the onset. The score therefore charges them twice:
for the direction of their effect, and for their error on the factual level at the query. The
contrast `pred(v) - pred(a_ref)`, with `a_ref` the factual treatment at the onset, drops the second
term. The detection-power study stores the sign accuracy of the contrast in every cell
(`contrast_sign_acc` in `../detection_power_2026-10/ident_v1_2.json`), but its paired intervals cover
the official score only. This folder adds the intervals for the contrast.

**Exploratory.** The study registered its predictions for the official score. It added the contrast
sign after its results on version 1.1.0, and this analysis was written when all scores were known.

## What it shows

Paired differences to `NaiveOLS` on version 1.2.0, in percentage points, with 95% intervals:

| Structure | Estimator | Official effect sign | Contrast sign |
|---|---|---|---|
| `back_door` | `BackDoorOLS` | +2.2 [+0.4, +3.9] | +3.8 [+2.0, +5.6] |
| `front_door` | `FrontDoorOLS` | +2.2 [-1.6, +5.7] | +10.5 [+5.4, +15.4] |
| `confounder_mediator` | `BackDoorOLS` | +0.6 [-1.7, +2.8] | -1.7 [-4.3, +0.9] |
| `confounder_mediator` | `FrontDoorOLS` | +4.0 [-0.6, +8.3] | +11.7 [+6.8, +16.8] |
| `mediator` | `do-SVAR` | +16.5 [+11.1, +21.9] | +18.9 [+11.7, +25.8] |
| `instrumental_variable` | `IV2SLS` | -20.0 [-23.2, -16.8] | -66.2 [-69.7, -62.7] |

- Adjustment helps more than the official score shows. The gain of front-door adjustment is hidden
  there by the error of the level forecast.
- A contrast of zero is an abstention and counts as wrong. This is why `IV2SLS` falls so far: its
  weak-instrument guard returns the pre-onset mean. `do-SVAR` returns a zero contrast where the
  history is too short for its fit.
- A constant forecast exceeds one half on the official score because the factual treatment moves the
  factual level and the effect in opposite directions. The deviation of the factual level from the
  pre-onset mean and the effect correlate at -0.111 over the 4,356 scored episodes.

`contrast_sign.md` holds every structure and estimator, and the effect RMSE against a zero effect.

## Gates

The script first reproduces the stored values of the study: every effect-sign, contrast-sign, call
rate and effect-RMSE cell, and every paired interval of the official score, 510 values in total. The
new intervals therefore differ from the old ones only in what is scored.

## Files

| File | Contents |
|---|---|
| `scripts/contrast_sign.py` | The analysis. Scoring and bootstrap are imported from the study |
| `contrast_sign.json` | Every number at full precision |
| `contrast_sign.md` | The tables, written by the script |

```bash
PYTHONPATH=src python results/reference/contrast_sign_2026-12/scripts/contrast_sign.py
```

The run takes under a minute and reads only the public predictions of the study.
