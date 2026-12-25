# Registration of six runs that answer review comments (December 2026)

Registered on 2026-12-25 by the commit that adds this file. The commit is pushed to the public
`main` branch before any run starts. `push_event.json`, added afterwards, holds GitHub's record of
that push. Author: Dennis Thumm.

An informal review of the camera-ready paper raised six questions that the released records cannot
answer. This file fixes, for each of them, what is run, which comparison counts and what is expected.

## 1. Rules

1. Every run is reported, whatever it shows.
2. The comparisons of Section 4 count. Everything else in the records is exploratory and is called
   so.
3. Intervals are 95% percentile intervals of a paired bootstrap with 2,000 resamples and seed
   20261001, the convention of `../detection_power_2026-10/`. Scoring functions and thresholds are
   imported from there. The resampled unit is the episode, and in run E the subject. The rows are
   not corrected for the number of comparisons.
4. An estimator's *effect sign* compares `pred(v) - y_obs` with `y_true - y_obs`. Its *contrast sign*
   compares `pred(v) - pred(a_ref)` with `y_true - y_obs`, where `a_ref` is the factual treatment.
   Both are scored on the episodes with an absolute effect of at least 0.1. A contrast of zero counts
   as wrong. The *effect RMSE* is the root mean square error of the contrast over all episodes. A
   *false effect* is an absolute contrast of at least 0.1 where the true effect is zero.
5. A failed gate stops its run. The failure and every change to the code after this commit go into
   `DEVIATIONS.md`.

## 2. What was known before

- **Run A.** The published rows. TabPFN 2.6 on the first 150 episodes per structure: 0.590 with the
  value and 0.531 without it, on 488 scored episodes of all nine structures. On the five structures
  where the evaluator adjusts, 0.657 and 0.512 on 201 scored episodes, and `NaiveOLS` 0.706 on the
  same ones. Chronos-2 on all episodes: 0.658 and 0.526. `NaiveOLS` 0.773. The point estimates of A3
  and A4 are therefore known, and only their intervals are new. **Run A is exploratory as a whole.**
- **Run B.** `FrontDoorOLS` reaches a contrast sign of 0.865 on `front_door` and 0.906 on
  `confounder_mediator`. The graph shows that its second regression leaves a path through the
  mediator of the previous step open (`scripts/adjustment_set_audit.py`). The self-test of this
  folder shows the bias on one simulated system with a long history.
- **Run C.** On `observed_confounder`, where the effect is zero, `BackDoorOLS` makes false effects in
  0.479 of the episodes and `LaggedBackDoorOLS` in 0.464. On `back_door` their contrast signs are
  close to 0.92.
- **Run D.** The two published transfer tasks. The author had also scored the same checkpoints on
  `dot-Continuous-v1` in an unpublished draft, with a window of one step and on the sign of the
  level. It pointed to a small response to the intervention inputs and to accuracies close to one
  half, so D1 and D2 are not blind predictions. The references on the queries of this run are
  known: pre-onset mean 0.584, `NaiveOLS` 0.525, generating model 0.880. The suite lies partly
  outside the training range of the model: its mean-reversion rates reach 2 and not 1, and its
  episodes have 200 observations and not 60 to 120.
- **Run E.** The published errors with the subject's own scale: 3.49 ± 0.04 mg/L over five seeds
  against 3.51 for the subject's own mean.
- **Run F.** The published accuracies of `NaiveOLS`: 0.53 on the regular, 0.61 on the jittered and
  0.65 on the Poisson grid.

Before this commit the following was executed, and nothing else. The self-test of runs B and C on
simulated systems. Runs B and C on 32 and run A on 8 episodes of version 1.1.0, to check shapes, speed
and that a reused TabPFN fit gives the packaged prediction, without reading a score. The export of the
suite for run D with its target statistics, the check of the model inputs, and the replay of the
trainer's evaluation, which reproduces the error stored in the checkpoints. The gates of runs E and F.
No prediction of a registered run exists at this commit.

## 3. What is run

- **A. Foundation models.** `predict_foundation.py` calls the packaged evaluator functions unchanged
  on all 12,150 episodes of `dot-Identifiability-v1` 1.2.0. Each episode is predicted at the
  intervention value, at the factual treatment of the onset row, and without the value. TabPFN is the
  regressor of version 2.6. It is scored on the five structures where the evaluator adjusts
  (`back_door`, `observed_confounder`, `confounder_mediator`, `front_door`, `mediator`), Chronos-2 on
  all nine. Gate: the published rows are reproduced.
- **B. Front-door with the lagged mediator.** `FrontDoorOLS-M1` adds the mediator of the previous step
  to the second regression of `FrontDoorOLS`, which closes the open path on both structures.
- **C. Nonlinear adjustment.** `NonlinearBackDoor` fits the four activations of the suite to a linear
  map of the variables of `LaggedBackDoorOLS` and keeps the best fit. On `back_door` and
  `observed_confounder` this family contains the true mechanism. Gate for B and C: the stored
  predictions of `FrontDoorOLS` and `LaggedBackDoorOLS` are reproduced.
- **D. Transfer model on synthetic data.** The five public checkpoints of the companion repository on
  the 6,600 queries of `dot-Continuous-v1` on untreated variables, and on 12,000 fresh samples of the
  prior the model was trained on, again without queries on the treated variable. Each query is
  predicted at the intervention value and at the mean factual treatment over the intervened rows up to
  the query. Accuracies are averaged over the five seeds before the bootstrap. Gate: the stored
  evaluation error of every checkpoint is reproduced.
- **E. Pharmacokinetics without the subject's own scale.** The same checkpoints on the warfarin task,
  converted to mg/L with the mean and the standard deviation of the other 31 subjects. The baseline
  predicts their mean. Gate: the published errors are reproduced with the old scale.
- **F. Step size.** The 9,999 episodes of `dot-ContinuousIrregular-v1` are rebuilt with Euler steps of
  at most 0.1. Models, grids, windows, values and queries stay the same, and the noise is drawn anew.
  The same regressions are scored by grid, without queries on the treated variable. Gate: the builder
  reproduces the released files with the released steps, and the published rows are reproduced.

## 4. Comparisons that count

| Id | Question | Comparison | Expectation |
|---|---|---|---|
| A1 | Does the value help TabPFN 2.6? | Effect sign with the value minus without it, on the scored episodes of its five structures | Above zero, interval excludes zero |
| A2 | Does TabPFN 2.6 beat the unadjusted regression? | Effect sign of TabPFN 2.6 minus `NaiveOLS`, same episodes | Below zero |
| A3 | Does the value help Chronos-2? | Effect sign with the value minus without it, all scored episodes | Above zero, interval excludes zero |
| A4 | Does Chronos-2 beat the unadjusted regression? | Effect sign of Chronos-2 minus `NaiveOLS`, same episodes | Below zero |
| B1 | Does closing the open path improve the front-door estimate? | Contrast sign of `FrontDoorOLS-M1` minus `FrontDoorOLS` on `front_door` | At most a few points, interval includes zero |
| C1 | Does the linear form cost accuracy where the adjustment is valid? | Effect RMSE of `NonlinearBackDoor` minus `LaggedBackDoorOLS` on `back_door` | Below zero |
| C2 | Does the linear form explain the false effects? | Rate of false effects of `NonlinearBackDoor` minus `LaggedBackDoorOLS` on `observed_confounder` | Below zero, but the rate stays above 0.10 because the histories are short |
| D1 | Does the transfer model respond to the intervention value? | Effect sign at the value minus at the factual treatment, on `dot-Continuous-v1` | Above zero and small |
| D2 | Is it better than a constant forecast? | Effect sign of the model at the value minus that of the pre-onset mean, on `dot-Continuous-v1` | Not above zero |
| E1 | Does the model beat the mean of the other subjects? | RMSE of the model minus RMSE of the baseline | Interval includes zero |
| F1 | Does the step size explain the gap between the grids? | Accuracy of `NaiveOLS` on the Poisson grid minus the regular grid, fine steps minus released steps | Below zero, the gap of 11.7 points shrinks by more than half |

D1 and D2 are also reported on the training prior. That tells a weak response of the model apart from
the shift between the training prior and the suite.

## 5. Interpretation fixed in advance

- **Run A** gives sizes and intervals. It supports no new claim about the models.
- **B1 includes zero:** the open path costs `FrontDoorOLS` no resolved accuracy on this suite.
  **B1 above zero:** the packaged estimator should read the mediator of the previous step.
- **D1 includes zero:** the model shows no measurable response to the intervention value on synthetic
  data, so the transfer tasks say nothing about causal estimation. **D1 above zero, D2 not:** the model reads the
  value, but its predictions are not better than a constant forecast. **Both above zero:** the model
  estimates effects on synthetic data, and the transfer tasks still do not test this.
- **C1 and C2 both below zero:** the linear form is one reason for the errors of the reference
  estimators. If the rate in C2 stays far above 0.10, the short history is another one. **Only one
  below zero:** the paper says which. **Neither:** the linear form is not the reason.
- **E1 below zero:** the model beats a constant that uses no measurement of the subject. **Otherwise:**
  its correlations describe the shape of the curves, and its error shows no gain over that constant.
- **F1 shrinks the gap by more than half:** the released grids differ mainly in their integration and
  not in their observation times. **Otherwise:** the step size is not the main reason for the gap. The
  paper reports either result.

## 6. Provenance

The runs use a clone of the public repository at the registering commit, the released suites, the
public companion repository `thummd/continuous-time-causal-pfn` at commit `f55b078` and its public
checkpoints (`phase13b_pnc000/p13b_pnc000_linear_seed0` to `seed4`). `code_manifest.sha256` lists the
digests of this file, of the scripts and of the code they import, with paths from the root of the
repository. `checkpoints.sha256` lists those of the checkpoints. `scripts/run.sh` holds the commands.
