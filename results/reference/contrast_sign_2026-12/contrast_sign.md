# Sign of the estimator's own contrast on dot-Identifiability-v1 1.2.0

Written by `scripts/contrast_sign.py`. Paired bootstrap over the scored episodes, 2000 resamples, seed 20261001. Exploratory.

## Accuracy: official effect sign / contrast sign

| Structure | Scored | NaiveOLS | do-SVAR | Router | BackDoorOLS | FrontDoorOLS | IV2SLS |
|---|---|---|---|---|---|---|---|
| bi_variate | 846 | 0.849 / 0.942 | 0.823 / 0.865 | 0.849 / 0.942 | 0.543 / 0.000 | 0.543 / 0.000 | 0.543 / 0.000 |
| back_door | 789 | 0.788 / 0.885 | 0.776 / 0.734 | 0.810 / 0.923 | 0.810 / 0.923 | 0.535 / 0.000 | 0.535 / 0.000 |
| mediator | 334 | 0.536 / 0.503 | 0.701 / 0.692 | 0.536 / 0.503 | 0.530 / 0.000 | 0.521 / 0.500 | 0.530 / 0.000 |
| front_door | 371 | 0.698 / 0.760 | 0.663 / 0.652 | 0.720 / 0.865 | 0.534 / 0.000 | 0.720 / 0.865 | 0.534 / 0.000 |
| confounder_mediator | 351 | 0.672 / 0.789 | 0.658 / 0.590 | 0.678 / 0.772 | 0.678 / 0.772 | 0.712 / 0.906 | 0.513 / 0.000 |
| instrumental_variable | 837 | 0.812 / 0.932 | 0.798 / 0.787 | 0.613 / 0.270 | 0.535 / 0.000 | 0.535 / 0.000 | 0.613 / 0.270 |
| bow_graph | 828 | 0.814 / 0.912 | 0.783 / 0.839 | 0.814 / 0.912 | 0.539 / 0.000 | 0.539 / 0.000 | 0.539 / 0.000 |
| pooled | 4356 | 0.773 / 0.862 | 0.766 / 0.768 | 0.741 / 0.750 | 0.598 / 0.229 | 0.566 / 0.185 | 0.550 / 0.052 |

An estimator that declines a structure returns the pre-onset mean, so its contrast is zero and its contrast accuracy 0.

## Difference to NaiveOLS

| Structure | Estimator | Effect sign | Contrast sign |
|---|---|---|---|
| bi_variate | do-SVAR | -0.026 [-0.046, -0.007] | -0.077 [-0.097, -0.057] |
| bi_variate | GraphRouter | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| back_door | BackDoorOLS | +0.022 [+0.004, +0.039] | +0.038 [+0.020, +0.056] |
| back_door | do-SVAR | -0.013 [-0.041, +0.014] | -0.151 [-0.181, -0.124] |
| back_door | GraphRouter | +0.022 [+0.004, +0.039] | +0.038 [+0.020, +0.056] |
| mediator | FrontDoorOLS | -0.015 [-0.054, +0.024] | -0.003 [-0.066, +0.060] |
| mediator | do-SVAR | +0.165 [+0.111, +0.219] | +0.189 [+0.117, +0.258] |
| mediator | GraphRouter | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| front_door | FrontDoorOLS | +0.022 [-0.016, +0.057] | +0.105 [+0.054, +0.154] |
| front_door | do-SVAR | -0.035 [-0.073, +0.005] | -0.108 [-0.151, -0.062] |
| front_door | GraphRouter | +0.022 [-0.016, +0.057] | +0.105 [+0.054, +0.154] |
| confounder_mediator | BackDoorOLS | +0.006 [-0.017, +0.028] | -0.017 [-0.043, +0.009] |
| confounder_mediator | FrontDoorOLS | +0.040 [-0.006, +0.083] | +0.117 [+0.068, +0.168] |
| confounder_mediator | do-SVAR | -0.014 [-0.057, +0.028] | -0.199 [-0.251, -0.148] |
| confounder_mediator | GraphRouter | +0.006 [-0.017, +0.028] | -0.017 [-0.043, +0.009] |
| instrumental_variable | IV2SLS | -0.200 [-0.232, -0.168] | -0.662 [-0.697, -0.627] |
| instrumental_variable | do-SVAR | -0.014 [-0.036, +0.006] | -0.145 [-0.170, -0.121] |
| instrumental_variable | GraphRouter | -0.200 [-0.232, -0.168] | -0.662 [-0.697, -0.627] |
| bow_graph | do-SVAR | -0.031 [-0.052, -0.011] | -0.072 [-0.093, -0.053] |
| bow_graph | GraphRouter | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| pooled | BackDoorOLS | -0.175 [-0.189, -0.162] | -0.633 [-0.648, -0.618] |
| pooled | IV2SLS | -0.223 [-0.238, -0.209] | -0.811 [-0.822, -0.798] |
| pooled | FrontDoorOLS | -0.207 [-0.222, -0.193] | -0.677 [-0.694, -0.660] |
| pooled | do-SVAR | -0.008 [-0.018, +0.003] | -0.095 [-0.107, -0.082] |
| pooled | GraphRouter | -0.032 [-0.041, -0.024] | -0.113 [-0.124, -0.101] |

NaiveOLS on `bi_variate` minus NaiveOLS on `bow_graph`: +0.035 [+0.001, +0.071] on the effect sign, +0.030 [+0.006, +0.056] on the contrast sign.

## Effect RMSE minus that of a zero effect, over all episodes

| Structure | Zero effect | NaiveOLS | do-SVAR | Router |
|---|---|---|---|---|
| bi_variate | 0.712 | -0.266 [-0.347, -0.185] | -0.256 [-0.340, -0.174] | -0.266 [-0.347, -0.185] |
| back_door | 0.767 | -0.244 [-0.363, -0.121] | -0.267 [-0.372, -0.164] | -0.305 [-0.414, -0.192] |
| observed_confounder | 0.000 | +0.292 [+0.259, +0.325] | +0.217 [+0.200, +0.235] | +0.312 [+0.279, +0.348] |
| mediator | 0.246 | +0.141 [+0.104, +0.185] | +0.054 [+0.013, +0.096] | +0.141 [+0.104, +0.185] |
| front_door | 0.248 | +0.209 [+0.124, +0.305] | +0.129 [+0.077, +0.191] | +0.200 [-0.028, +0.467] |
| confounder_mediator | 0.285 | +0.077 [-0.037, +0.169] | -0.008 [-0.109, +0.070] | +0.097 [-0.020, +0.194] |
| instrumental_variable | 0.706 | -0.272 [-0.346, -0.201] | -0.207 [-0.273, -0.144] | -0.034 [-0.097, +0.027] |
| unobserved_confounder | 0.000 | +0.345 [+0.314, +0.376] | +0.362 [+0.324, +0.402] | +0.000 [+0.000, +0.000] |
| bow_graph | 0.619 | -0.132 [-0.192, -0.076] | -0.123 [-0.182, -0.066] | -0.132 [-0.192, -0.076] |
| pooled | 0.492 | -0.072 [-0.102, -0.041] | -0.092 [-0.120, -0.065] | -0.058 [-0.097, -0.010] |

## Why a constant forecast exceeds one half on the effect sign

Over the 4356 scored episodes the deviation of the factual level from the pre-onset mean and the effect correlate at -0.111. The pre-onset mean predicts the sign of the effect in 0.535 of them.
