# Eight statements checked against stored results (December 2026)

A check of the paper against this repository found eight statements that no record held on its
own. This folder recomputes them. Only Section 7 simulates trajectories, and no model is trained
or asked for a new prediction.

| File | Contents |
|---|---|
| `scripts/claim_check.py` | Sections 1 to 4, from files of this repository. It first reproduces the stored value next to each new one |
| `claim_check.json` | Its output |
| `scripts/query_rule.py` | Section 5, from the released files of two suites |
| `query_rule.json` | Its output |
| `scripts/regime_hidden_nodes.py` | Section 6, from the seeds and the released graphs of `dot-RegimeSwitch-v1` |
| `regime_hidden_nodes.json` | Its counts |
| `dot-RegimeSwitch-v1-<version>_hidden_nodes.jsonl.gz` | The hidden columns of every episode, one line per episode |
| `scripts/effect_decay.py` | Section 7, from the 800 systems that the script of Figure 4 draws |
| `effect_decay.json` | Its curve, with the number of episodes at every offset, split by whether the treatment is still held |
| `scripts/transfer_contrast.py` | Section 8, from the stored predictions of run D in `../review_runs_2026-12/` |
| `transfer_contrast.json` | The size of the contrast on all queries and on the scored ones, by checkpoint |

**Exploratory.** No prediction was registered for these checks. The third script takes about a
minute with eight workers, and each of the others takes less than a minute:

```bash
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/claim_check.py
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/query_rule.py
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/regime_hidden_nodes.py --workers 8
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/effect_decay.py
PYTHONPATH=src python results/reference/claim_check_2026-12/scripts/transfer_contrast.py
```

## 1. The registered tests by trained structure

The three registered tests of the Do-Over-Time PFN score six structures. The models train on
three of them, `back_door`, `front_door` and `instrumental_variable`. The gain of the two later
tests comes mostly from these three.

| Test | Structures | Scored | Value visible | Value withheld | Difference in points |
|---|---|---|---|---|---|
| Re-test (`prereg_2026-09`) | All six | 3,528 | 0.538 | 0.544 | -0.7 [-1.2, -0.1] |
| | Trained | 1,997 | 0.540 | 0.544 | -0.4 [-1.5, +0.7] |
| | Not trained | 1,531 | 0.535 | 0.545 | -1.0 [-2.0, +0.0] |
| First later test (`prereg_2026-11`) | All six | 3,528 | 0.653 | 0.526 | +12.6 [+10.3, +15.0] |
| | Trained | 1,997 | 0.731 | 0.524 | +20.6 [+18.7, +22.5] |
| | Not trained | 1,531 | 0.551 | 0.529 | +2.2 [-3.9, +8.3] |
| Second later test (`prereg_2026-10_s15`) | All six | 3,528 | 0.662 | 0.527 | +13.5 [+12.0, +15.1] |
| | Trained | 1,997 | 0.747 | 0.529 | +21.8 [+19.9, +23.7] |
| | Not trained | 1,531 | 0.551 | 0.524 | +2.7 [-0.2, +5.6] |

The accuracies are means over three seeds. The interval runs between the outer ends of the
seed interval and the episode bootstrap, as in the registered labels. The registered analyses
store the rows for all six and for the trained structures. The rows for the other three are new.

## 2. The interval of prediction P5

P5 of `detection_power_2026-10` says that an unobserved confounder costs `NaiveOLS` accuracy.
`NaiveOLS` finds the sign of 718 of 846 effects on `bi_variate` and of 674 of 828 on
`bow_graph`, a loss of 3.5 points.

| Interval | Lower end | Upper end |
|---|---|---|
| Registered, 2,000 resamples and one fixed seed | +0.10 | 7.06 |
| 400,000 resamples | -0.12 | 7.06 |
| Wald | -0.12 | 7.05 |

The registered rule asks for an interval above zero, and the registered seed gives one. Only
17% of 2,000 other seeds do. P5 stays confirmed under its rule, but the lower end is zero within
the error of the bootstrap. Read the loss as 3.5 points with an interval from about 0 to 7.1.

## 3. Where `do-SVAR` abstains

`do-SVAR` returns the mean before the onset when the history is too short for its regression.
It does so in 1,747 of 12,150 episodes, all with an onset at step 50 or earlier. Its contrast is
then zero. The table gives the RMSE of the effect.

| Estimator | All episodes | `do-SVAR` fits | `do-SVAR` abstains |
|---|---|---|---|
| `do-SVAR` | 0.400 | 0.391 | 0.449 |
| `GraphRouter` | 0.434 | 0.376 | 0.685 |
| `NaiveOLS` | 0.421 | 0.376 | 0.624 |
| `NaiveOLS` with the same abstentions | 0.387 | 0.376 | 0.449 |
| Effect of zero | 0.492 | 0.499 | 0.449 |

The lowest pooled error of `do-SVAR` therefore comes from its abstentions. Where it fits its
model, the unadjusted regression has the lower error. On short histories an estimate of zero is
better than an unstable regression.

## 4. The size of the surviving graphs

`audit_2026-09/half_diverged_scaling.json` stores 1,000 generic episodes at `N_max = 60` and
`K_max = 8`. An arm diverges in 657 of them at the first attempt and in 187 after three retries.

| Episodes | Count | Median number of variables |
|---|---|---|
| First attempt | 1,000 | 28 |
| Last attempt | 1,000 | 13 |
| Survivors, last attempt without a diverged arm | 813 | 8 |

The stored `N_median` of 13 covers all 1,000 last attempts, the diverged ones included. The
survivors are smaller still. Retries therefore select small graphs.

The table follows the retry rule of the package, which redraws while either arm has diverged.
Before 0.2.0 the package redrew only while both arms had diverged. Under that rule 806 episodes
survive, with a median of 9 variables.

## 5. The query of the two larger suites

`dot-Wide-v1` and `dot-RegimeSwitch-v1` 1.1.0 query the untreated variable that the intervention
moves most at the last step of its window. Every episode of the released files follows this rule.
The rule raises the share of queries with an absolute effect of at least 0.1.

| Suite | Episodes | Follow the rule | Queried variable | Average untreated variable |
|---|---|---|---|---|
| `dot-Wide-v1` 1.0.0 | 10,000 | 10,000 | 89.3% | 35.6% |
| `dot-RegimeSwitch-v1` 1.1.0 | 9,999 | 9,999 | 78.8% | 46.1% |

A score on these suites describes strongly affected variables and not a random one. In 625
episodes of `dot-RegimeSwitch-v1` only one variable is untreated, so there is no choice.

## 6. The hidden nodes of `dot-RegimeSwitch-v1`

The prior gives every regime its own graph and hides each node with a probability of up to 30%.
The builder of the regime-switching systems renames all nodes and loses the marks. The suite
therefore releases the hidden nodes as ordinary columns. The script samples the graphs of every
episode again from its seed and reads the marks before they are lost.

| Version | Episodes | With a hidden node | With an untreated one | With an untreated one in a visited regime |
|---|---|---|---|---|
| 1.0.0 | 9,999 | 8,887 (88.9%) | 8,029 (80.3%) | Not recorded |
| 1.1.0 | 9,999 | 8,889 (88.9%) | 8,033 (80.3%) | 7,554 (75.5%) |

A node can be hidden in one regime and not in another. The two files with the hidden columns
therefore list them regime by regime. In the line `{"idx":0,"hidden_by_regime":[[2,4],[]]}`
columns 2 and 4 of episode 0 are hidden in the first regime, and none is hidden in the second.
A study of hidden variables should mask these columns or leave the suite out.

## 7. The curve of Figure 4

Figure 4 of the paper shows how the effect of a hard intervention on the outcome of `back_door`
changes with the number of steps after the onset. `scripts/fig_effect_decay.py` draws it from 800
continuous-time systems with shared noise. This record draws the same systems again and stores the
curve, so that the sentence on the figure rests on a file.

| Steps after the onset | 0 | 1 | 2 | 3 | 5 | 10 | 13 | 14 | 20 | 35 |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean absolute effect | 0.000 | 0.957 | 0.886 | 1.017 | 0.994 | 0.953 | 0.939 | 0.857 | 0.705 | 0.365 |
| Episodes | 800 | 800 | 800 | 800 | 800 | 795 | 790 | 788 | 752 | 597 |
| Episodes that still hold the treatment | 800 | 800 | 800 | 800 | 799 | 735 | 669 | 643 | 459 | 147 |
| Their mean | 0.000 | 0.957 | 0.886 | 1.017 | 0.994 | 0.979 | 1.024 | 0.948 | 0.964 | 0.982 |
| Mean of the others | n/a | n/a | n/a | n/a | 0.596 | 0.646 | 0.470 | 0.453 | 0.301 | 0.163 |

The effect is the absolute difference of the two arms, in standard deviations of the factual
outcome over its trajectory. The mean peaks 3 steps after the onset, at 1.017. From step 1 to
step 13 it stays between 0.886 and 1.017. Every later mean is lower, at most 0.870, and the
mean falls to 0.365 at step 35. Step 13 is the last one from which every later mean lies below
every mean since step 1, a reading that uses no threshold.

**Why the curve falls.** The generator holds the treatment only inside a window. In these systems
a window has 5 to 56 rows, with a median of 23. While the treatment is held, the mean effect stays
between 0.886 and 1.088 at every step from 1 to 35. After its release the effect fades, and these
episodes average between 0.163 and 0.709. The curve of the figure therefore falls because more and
more windows have closed, and not because the effect fades under a held treatment. At step 10,
735 of 795 episodes still hold the treatment, at step 20 459 of 752, and at step 35 147 of 597. The first
version of this section, of 2026-12-27, said that the decline starts about ten steps after the
peak. That describes the mean over these 800 systems and not the dynamics of a system, so the
sentence was replaced on the same day.

A trajectory that ends before an offset does not contribute to it. The number of episodes
therefore falls from 800 to 597, and the later means are not means over all 800 systems.

## 8. The contrast of the transfer model on the scored queries

Run D of `../review_runs_2026-12/` asks whether the transfer model responds to the intervention
value on synthetic data. Its contrast is the prediction at the intervention value minus the
prediction at the factual treatment value. The record of run D gives the median size of this
contrast over all 6,600 queries of `dot-Continuous-v1`, next to the median effect over the 1,953
scored queries. The two medians describe different sets of queries. This record puts both on
the same set, from the stored predictions of the five checkpoints.

| Queries | Count | Median absolute effect | Median absolute contrast, by checkpoint |
|---|---|---|---|
| All | 6,600 | 0.000 | 0.0003 to 0.0009 |
| Scored, absolute effect of at least 0.1 | 1,953 | 0.477 | 0.0005 to 0.0015 |

On the scored queries the contrast is about 300 to 1,000 times smaller than the effect. The
treatment moves by a median of 1.58 between the two predictions, and the largest contrast of a
checkpoint on these queries is between 0.07 and 0.16. The two predictions fall on different sides
of the factual level in at most 2 of the 1,953 queries. The model therefore responds to the value,
but far too weakly to change a score. Over all queries the comparison would mislead in the other
direction, because 3,079 effects are exactly zero and the median effect is zero to three decimals.

On fresh samples of the model's own training prior the picture is the same: a median contrast of
0.0003 to 0.0010 on the 987 scored of 8,993 queries, against a median effect of 0.532.

## Gates

`claim_check.py` stops without writing if a stored value is not reproduced:

- The pooled and the trained difference of each registered test, with the bootstrap interval.
- The loss of P5 and its two sample sizes.
- The two stored medians and the number of diverged episodes.

`claim_check.py` and `query_rule.py` log the target statistics of both arms. They stop if an arm
is not finite, does not vary, or is zero on more than half of the queries.

`regime_hidden_nodes.py` reads no target. It stops if the sampled graphs of any episode are not
the released ones.

`effect_decay.py` logs the target statistics of both arms and stops on a degenerate arm. It also
stops if the arms of a system differ before the onset, or if its curve differs from the curve of
the figure script.

`transfer_contrast.py` logs the target statistics of both arms and stops on a degenerate arm. It
also stops if it does not reproduce the number of queries, the number of scored queries and the
two medians that the record of run D stores.
