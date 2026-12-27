# Six runs that answer review comments (December 2026)

`REGISTRATION.md` fixes the questions, the comparisons that count and the expectations. Commit
`fd470d5` adds it. GitHub recorded its push to the public `main` branch at 2026-12-25 21:09:37 UTC
(`push_event.json`), and the first run started at 21:10:13 UTC. `DEVIATIONS.md` lists two starts that
stopped before any score and one change to the code.

## The registered comparisons

Every difference is a minus b with a 95% percentile interval of a paired bootstrap. Accuracies are
fractions, and their differences are in percentage points. The rows are not corrected for the number
of comparisons. Eight of the eleven came out as expected.

| Id | Comparison | a | b | a minus b | 95% interval | Expected | As expected |
|---|---|---|---|---|---|---|---|
| A1 | TabPFN 2.6 with the value and without it, effect sign, 1,845 scored episodes | 0.626 | 0.537 | +8.9 | +7.4 to +10.5 | Above zero | Yes |
| A2 | TabPFN 2.6 and `NaiveOLS`, effect sign, same episodes | 0.626 | 0.702 | -7.6 | -9.5 to -5.6 | Below zero | Yes |
| A3 | Chronos-2 with the value and without it, effect sign, 4,356 scored episodes | 0.658 | 0.526 | +13.2 | +12.1 to +14.3 | Above zero | Yes |
| A4 | Chronos-2 and `NaiveOLS`, effect sign, same episodes | 0.658 | 0.773 | -11.5 | -12.8 to -10.4 | Below zero | Yes |
| B1 | `FrontDoorOLS-M1` and `FrontDoorOLS`, contrast sign on `front_door`, 371 scored episodes | 0.908 | 0.865 | +4.3 | +2.2 to +6.7 | Includes zero | **No** |
| C1 | `NonlinearBackDoor` and `LaggedBackDoorOLS`, effect RMSE on `back_door`, 1,350 episodes | 0.475 | 0.508 | -0.033 | -0.100 to +0.038 | Below zero | **No**, includes zero |
| C2 | The same two, false effects on `observed_confounder`, 1,350 episodes | 0.444 | 0.464 | -2.1 | -3.9 to -0.4 | Below zero, rate above 0.10 | Yes |
| D1 | Transfer model at the value and at the factual treatment, effect sign on `dot-Continuous-v1`, 1,953 scored queries | 0.583 | 0.583 | 0.0 | -0.1 to +0.1 | Above zero and small | **No**, includes zero |
| D2 | Transfer model at the value and the pre-onset mean, same queries | 0.583 | 0.584 | -0.1 | -0.3 to +0.1 | Not above zero | Yes |
| E1 | Transfer model and the mean of the other subjects, warfarin, RMSE in mg/L, 32 subjects | 3.778 | 3.796 | -0.018 | -0.050 to +0.008 | Includes zero | Yes |
| F1 | Lead of the Poisson over the regular grid, `NaiveOLS`, steps of at most 0.1 and released steps | -0.1 | +11.7 | -11.7 | -19.2 to -4.2 | Below zero, gap halved | Yes |

In row F1 the columns a and b are themselves gaps in percentage points.

## Reading, as fixed in the registration

- **Run A** gives sizes and intervals and supports no new claim about the models. Both gain from the
  value, and both stay below the unadjusted regression on the sign.
- **B1 is above zero.** The open path through the mediator of the previous step costs `FrontDoorOLS`
  accuracy. The estimator should read that mediator. `FrontDoorOLS` belongs to the scripts of
  `../detection_power_2026-10/`, and its published rows stay as they are.
- **Only C2 is below zero.** The linear form explains 2.1 points of the false effects of the back-door
  regression. It explains no resolved part of its effect error on `back_door`. The rate stays at 44%, far
  above 0.10, so the short history is another reason. The exploratory table below supports this.
- **D1 includes zero.** The transfer model shows no measurable response to the intervention value on
  synthetic data. The two transfer tasks therefore say nothing about causal estimation. This reading
  was fixed before the run and concerns the effect sign. The predictions themselves do move with the
  value, far too little to change a sign. Over all 6,600 queries the median absolute contrast lies
  between 0.0003 and 0.0009 by seed. The median effect of 0.48 covers the 1,953 scored queries only,
  on which the median contrast lies between 0.0005 and 0.0015. This bullet set the two medians side
  by side until 2026-12-27, see Section 8 of `../claim_check_2026-12/`.
- **E1 includes zero.** The correlations of the warfarin task describe the shape of the curves. The
  error shows no gain over a constant that uses no measurement of the subject.
- **F1 shrinks the gap by more than half.** The released grids differ mainly in their integration and
  not in their observation times.

## Exploratory results

- **Run A, size of the effect.** Both models predict an effect of at least 0.1 in fewer episodes than
  `NaiveOLS`, 21.6% against 53.9% and 24.8% against 59.2%. Their effect RMSE is lower: 0.344 against 0.412 for TabPFN 2.6 (difference -0.068, from -0.113 to -0.021) and 0.355 against
  0.421 for Chronos-2 (-0.066, from -0.088 to -0.045). They also make fewer false effects. TabPFN 2.6
  makes them in 17.3% of the episodes of `observed_confounder` against 45.0%, and Chronos-2 in 14.1% of the
  episodes of both controls against 47.2%. On the contrast sign they trail by 5.1 and 4.1 points.
- **Run A, sign of the level.** On the metric of the first release the gains from the value are 0.9 points
  for TabPFN 2.6 and 3.1 points for Chronos-2 (`exploratory.json`).
- **Run B, second structure.** On `confounder_mediator` the added mediator does not help. The contrast sign
  moves by -1.4 points (-3.1 to +0.3), and the effect RMSE rises by 0.018 (0.004 to 0.036).
- **Run C, last state.** Predicting from the last state instead of the average one raises the effect sign on
  `back_door` by 3.3 points (1.3 to 5.3) and lowers the contrast sign by 1.5 points (0.8 to 2.4).
- **Run D, training prior.** On fresh samples of the prior the model was trained on, the accuracy is 0.502
  at the value, at the factual treatment and for the pre-onset mean. The missing response is therefore not
  explained by the shift between that prior and the suite.
- **Run F, other rows.** With the fine steps `NaiveOLS` scores 0.715, 0.709 and 0.715 on the regular,
  jittered and Poisson grids, against 0.532, 0.612 and 0.649 with the released ones. The gain on the regular
  grid is 18.3 points (12.8 to 23.8). The standard deviation of the factual level there falls from 4.42 to
  0.31.
- **False effects and the length of the history** (`exploratory.json`, computed after the runs). On
  `observed_confounder` every regression makes fewer false effects when it has more steps before the onset.

| Steps before the onset | Episodes | `NaiveOLS` | `BackDoorOLS` | `LaggedBackDoorOLS` | `NonlinearBackDoor` |
|---|---|---|---|---|---|
| 10 to 30 | 142 | 0.627 | 0.697 | 0.690 | 0.676 |
| 31 to 60 | 222 | 0.518 | 0.581 | 0.554 | 0.554 |
| 61 to 100 | 300 | 0.440 | 0.477 | 0.450 | 0.457 |
| 101 to 150 | 388 | 0.428 | 0.451 | 0.438 | 0.402 |
| 151 to 189 | 298 | 0.352 | 0.336 | 0.339 | 0.292 |

  The intervention value multiplies the error of the coefficient. It lies outside the range of the treatment
  before the onset in 67.6% of the 12,150 episodes, at a median distance of 4.0 standard deviations from its
  mean.

## Files

| File | Contents |
|---|---|
| `identifiability.json`, `identifiability.md` | Runs A, B and C: gates, scores and paired comparisons, pooled and by structure |
| `ident_v1_2_tabpfn.parquet`, `ident_v1_2_chronos.parquet` | Run A: three predictions for each of the 12,150 episodes, with a JSON file of settings and versions each |
| `ident_v1_2_adjustment.parquet` | Runs B and C: predictions of the new and the reproduced regressions |
| `transfer_synthetic.json`, `transfer_synthetic.parquet` | Run D: scores, and the predictions of the five checkpoints on both data sets |
| `warfarin_scale.json` | Run E |
| `step_size.json` | Run F |
| `exploratory.json` | The two tables computed after the runs by `scripts/exploratory.py` |
| `scripts/run.sh` | The commands |

Every gate passed. The published rows of TabPFN 2.6 and Chronos-2, the stored predictions of the two
reproduced regressions, the stored evaluation errors of the five checkpoints, the published warfarin errors
and all 9,999 released episodes of `dot-ContinuousIrregular-v1` are reproduced.
