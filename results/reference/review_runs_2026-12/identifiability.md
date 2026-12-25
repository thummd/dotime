# Runs A, B and C on dot-Identifiability-v1 1.2.0

Written by `scripts/score_identifiability.py`. Paired bootstrap over episodes, 2000 resamples, seed 20261001. Differences of accuracies and rates are in percentage points.

## Run A: TabPFN 2.6

| Group | Estimator | Scored | Effect sign | Contrast sign | Effect RMSE | Predicted effect of at least 0.1 |
|---|---|---|---|---|---|---|
| pooled | TabPFN 2.6 | 1845 | 0.626 | 0.721 | 0.344 | 0.216 |
| pooled | TabPFN 2.6 without the value | 1845 | 0.537 | 0.000 | 0.398 | 0.000 |
| pooled | NaiveOLS | 1845 | 0.702 | 0.772 | 0.412 | 0.539 |
| pooled | LinearAdjustment | 1845 | 0.714 | 0.806 | 0.382 | 0.433 |
| pooled | Mean | 1845 | 0.530 | 0.000 | 0.398 | 0.000 |
| pooled | Zero | 1845 | 0.518 | 0.000 | 0.398 | 0.000 |
| back_door | TabPFN 2.6 | 789 | 0.683 | 0.811 | 0.633 | 0.410 |
| back_door | TabPFN 2.6 without the value | 789 | 0.535 | 0.000 | 0.767 | 0.000 |
| back_door | NaiveOLS | 789 | 0.788 | 0.885 | 0.523 | 0.713 |
| back_door | LinearAdjustment | 789 | 0.810 | 0.923 | 0.462 | 0.699 |
| back_door | Mean | 789 | 0.535 | 0.000 | 0.767 | 0.000 |
| back_door | Zero | 789 | 0.504 | 0.000 | 0.767 | 0.000 |
| observed_confounder | TabPFN 2.6 | 0 | n/a | n/a | 0.100 | 0.173 |
| observed_confounder | TabPFN 2.6 without the value | 0 | n/a | n/a | 0.000 | 0.000 |
| observed_confounder | NaiveOLS | 0 | n/a | n/a | 0.292 | 0.450 |
| observed_confounder | LinearAdjustment | 0 | n/a | n/a | 0.312 | 0.479 |
| observed_confounder | Mean | 0 | n/a | n/a | 0.000 | 0.000 |
| observed_confounder | Zero | 0 | n/a | n/a | 0.000 | 0.000 |
| confounder_mediator | TabPFN 2.6 | 351 | 0.607 | 0.672 | 0.263 | 0.221 |
| confounder_mediator | TabPFN 2.6 without the value | 351 | 0.533 | 0.000 | 0.285 | 0.000 |
| confounder_mediator | NaiveOLS | 351 | 0.672 | 0.789 | 0.361 | 0.518 |
| confounder_mediator | LinearAdjustment | 351 | 0.678 | 0.772 | 0.382 | 0.519 |
| confounder_mediator | Mean | 351 | 0.513 | 0.000 | 0.285 | 0.000 |
| confounder_mediator | Zero | 351 | 0.550 | 0.000 | 0.285 | 0.000 |
| front_door | TabPFN 2.6 | 371 | 0.615 | 0.730 | 0.218 | 0.193 |
| front_door | TabPFN 2.6 without the value | 371 | 0.550 | 0.000 | 0.248 | 0.000 |
| front_door | NaiveOLS | 371 | 0.698 | 0.760 | 0.458 | 0.564 |
| front_door | LinearAdjustment | 371 | 0.720 | 0.865 | 0.448 | 0.319 |
| front_door | Mean | 371 | 0.534 | 0.000 | 0.248 | 0.000 |
| front_door | Zero | 371 | 0.509 | 0.000 | 0.248 | 0.000 |
| mediator | TabPFN 2.6 | 334 | 0.524 | 0.548 | 0.253 | 0.081 |
| mediator | TabPFN 2.6 without the value | 334 | 0.530 | 0.000 | 0.246 | 0.000 |
| mediator | NaiveOLS | 334 | 0.536 | 0.503 | 0.387 | 0.449 |
| mediator | LinearAdjustment | 334 | 0.521 | 0.500 | 0.267 | 0.152 |
| mediator | Mean | 334 | 0.530 | 0.000 | 0.246 | 0.000 |
| mediator | Zero | 334 | 0.524 | 0.000 | 0.246 | 0.000 |

| Group | Difference to | Effect sign | Contrast sign | Effect RMSE | Predicted effect of at least 0.1 |
|---|---|---|---|---|---|
| pooled | TabPFN 2.6 without the value | +8.9 [+7.4, +10.5] | +72.1 [+70.0, +74.1] | -0.054 [-0.066, -0.042] | +21.6 [+20.6, +22.6] |
| pooled | NaiveOLS | -7.6 [-9.5, -5.6] | -5.1 [-7.5, -2.8] | -0.068 [-0.113, -0.021] | -32.3 [-33.6, -31.0] |
| pooled | LinearAdjustment | -8.8 [-10.6, -7.0] | -8.5 [-10.7, -6.3] | -0.038 [-0.124, +0.032] | -21.8 [-23.0, -20.6] |
| pooled | Zero | +10.8 [+8.5, +13.1] | +72.1 [+70.0, +74.1] | -0.054 [-0.066, -0.042] | +21.6 [+20.6, +22.6] |
| back_door | TabPFN 2.6 without the value | +14.8 [+12.2, +17.6] | +81.1 [+78.3, +83.9] | -0.134 [-0.163, -0.100] | +41.0 [+38.4, +43.7] |
| back_door | NaiveOLS | -10.5 [-13.6, -7.5] | -7.4 [-10.3, -4.4] | +0.110 [+0.004, +0.220] | -30.4 [-33.1, -27.6] |
| back_door | LinearAdjustment | -12.7 [-15.7, -9.6] | -11.2 [-13.9, -8.2] | +0.171 [+0.062, +0.277] | -28.9 [-31.6, -26.1] |
| back_door | Zero | +17.9 [+14.3, +21.5] | +81.1 [+78.3, +83.9] | -0.134 [-0.163, -0.100] | +41.0 [+38.4, +43.7] |
| observed_confounder | TabPFN 2.6 without the value | n/a | n/a | +0.100 [+0.089, +0.111] | +17.3 [+15.3, +19.2] |
| observed_confounder | NaiveOLS | n/a | n/a | -0.192 [-0.224, -0.161] | -27.7 [-30.7, -24.8] |
| observed_confounder | LinearAdjustment | n/a | n/a | -0.212 [-0.247, -0.180] | -30.6 [-33.5, -27.8] |
| observed_confounder | Zero | n/a | n/a | +0.100 [+0.089, +0.111] | +17.3 [+15.3, +19.2] |
| confounder_mediator | TabPFN 2.6 without the value | +7.4 [+4.0, +10.8] | +67.2 [+62.1, +72.1] | -0.022 [-0.042, -0.001] | +22.1 [+20.0, +24.3] |
| confounder_mediator | NaiveOLS | -6.6 [-11.1, -2.0] | -11.7 [-17.1, -6.3] | -0.098 [-0.175, -0.002] | -29.6 [-32.4, -26.9] |
| confounder_mediator | LinearAdjustment | -7.1 [-12.0, -2.6] | -10.0 [-15.4, -4.6] | -0.119 [-0.199, -0.020] | -29.7 [-32.7, -26.8] |
| confounder_mediator | Zero | +5.7 [+0.6, +11.1] | +67.2 [+62.1, +72.1] | -0.022 [-0.042, -0.001] | +22.1 [+20.0, +24.3] |
| front_door | TabPFN 2.6 without the value | +6.5 [+3.8, +9.2] | +73.0 [+68.5, +77.4] | -0.030 [-0.043, -0.017] | +19.3 [+17.2, +21.5] |
| front_door | NaiveOLS | -8.4 [-12.4, -4.3] | -3.0 [-8.6, +2.7] | -0.240 [-0.336, -0.157] | -37.1 [-40.1, -34.1] |
| front_door | LinearAdjustment | -10.5 [-14.3, -7.0] | -13.5 [-18.3, -8.9] | -0.230 [-0.495, -0.003] | -12.6 [-15.0, -10.1] |
| front_door | Zero | +10.5 [+5.9, +15.1] | +73.0 [+68.5, +77.4] | -0.030 [-0.043, -0.017] | +19.3 [+17.2, +21.5] |
| mediator | TabPFN 2.6 without the value | -0.6 [-3.3, +2.1] | +54.8 [+49.7, +59.9] | +0.007 [-0.001, +0.013] | +8.1 [+6.7, +9.6] |
| mediator | NaiveOLS | -1.2 [-5.4, +3.3] | +4.5 [-2.7, +12.0] | -0.134 [-0.178, -0.098] | -36.7 [-39.6, -34.0] |
| mediator | LinearAdjustment | +0.3 [-2.4, +3.3] | +4.8 [-1.5, +11.7] | -0.014 [-0.032, +0.000] | -7.0 [-9.1, -5.0] |
| mediator | Zero | +0.0 [-5.4, +5.4] | +54.8 [+49.7, +59.9] | +0.007 [-0.001, +0.013] | +8.1 [+6.7, +9.6] |

## Run A: Chronos-2

| Group | Estimator | Scored | Effect sign | Contrast sign | Effect RMSE | Predicted effect of at least 0.1 |
|---|---|---|---|---|---|---|
| pooled | Chronos-2 | 4356 | 0.658 | 0.822 | 0.355 | 0.248 |
| pooled | Chronos-2 without the value | 4356 | 0.526 | 0.000 | 0.492 | 0.000 |
| pooled | NaiveOLS | 4356 | 0.773 | 0.862 | 0.421 | 0.592 |
| pooled | Mean | 4356 | 0.535 | 0.000 | 0.492 | 0.000 |
| pooled | Zero | 4356 | 0.531 | 0.000 | 0.492 | 0.000 |
| bi_variate | Chronos-2 | 846 | 0.681 | 0.890 | 0.495 | 0.349 |
| bi_variate | Chronos-2 without the value | 846 | 0.531 | 0.000 | 0.712 | 0.000 |
| bi_variate | NaiveOLS | 846 | 0.849 | 0.942 | 0.446 | 0.723 |
| bi_variate | Mean | 846 | 0.543 | 0.000 | 0.712 | 0.000 |
| bi_variate | Zero | 846 | 0.541 | 0.000 | 0.712 | 0.000 |
| back_door | Chronos-2 | 789 | 0.674 | 0.844 | 0.506 | 0.344 |
| back_door | Chronos-2 without the value | 789 | 0.506 | 0.000 | 0.767 | 0.000 |
| back_door | NaiveOLS | 789 | 0.788 | 0.885 | 0.523 | 0.713 |
| back_door | Mean | 789 | 0.535 | 0.000 | 0.767 | 0.000 |
| back_door | Zero | 789 | 0.504 | 0.000 | 0.767 | 0.000 |
| observed_confounder | Chronos-2 | 0 | n/a | n/a | 0.095 | 0.130 |
| observed_confounder | Chronos-2 without the value | 0 | n/a | n/a | 0.000 | 0.000 |
| observed_confounder | NaiveOLS | 0 | n/a | n/a | 0.292 | 0.450 |
| observed_confounder | Mean | 0 | n/a | n/a | 0.000 | 0.000 |
| observed_confounder | Zero | 0 | n/a | n/a | 0.000 | 0.000 |
| mediator | Chronos-2 | 334 | 0.542 | 0.578 | 0.242 | 0.159 |
| mediator | Chronos-2 without the value | 334 | 0.500 | 0.000 | 0.246 | 0.000 |
| mediator | NaiveOLS | 334 | 0.536 | 0.503 | 0.387 | 0.449 |
| mediator | Mean | 334 | 0.530 | 0.000 | 0.246 | 0.000 |
| mediator | Zero | 334 | 0.524 | 0.000 | 0.246 | 0.000 |
| front_door | Chronos-2 | 371 | 0.580 | 0.682 | 0.243 | 0.198 |
| front_door | Chronos-2 without the value | 371 | 0.518 | 0.000 | 0.248 | 0.000 |
| front_door | NaiveOLS | 371 | 0.698 | 0.760 | 0.458 | 0.564 |
| front_door | Mean | 371 | 0.534 | 0.000 | 0.248 | 0.000 |
| front_door | Zero | 371 | 0.509 | 0.000 | 0.248 | 0.000 |
| confounder_mediator | Chronos-2 | 351 | 0.578 | 0.726 | 0.232 | 0.156 |
| confounder_mediator | Chronos-2 without the value | 351 | 0.541 | 0.000 | 0.285 | 0.000 |
| confounder_mediator | NaiveOLS | 351 | 0.672 | 0.789 | 0.361 | 0.518 |
| confounder_mediator | Mean | 351 | 0.513 | 0.000 | 0.285 | 0.000 |
| confounder_mediator | Zero | 351 | 0.550 | 0.000 | 0.285 | 0.000 |
| instrumental_variable | Chronos-2 | 837 | 0.693 | 0.882 | 0.476 | 0.368 |
| instrumental_variable | Chronos-2 without the value | 837 | 0.530 | 0.000 | 0.706 | 0.000 |
| instrumental_variable | NaiveOLS | 837 | 0.812 | 0.932 | 0.434 | 0.705 |
| instrumental_variable | Mean | 837 | 0.535 | 0.000 | 0.706 | 0.000 |
| instrumental_variable | Zero | 837 | 0.523 | 0.000 | 0.706 | 0.000 |
| unobserved_confounder | Chronos-2 | 0 | n/a | n/a | 0.116 | 0.153 |
| unobserved_confounder | Chronos-2 without the value | 0 | n/a | n/a | 0.000 | 0.000 |
| unobserved_confounder | NaiveOLS | 0 | n/a | n/a | 0.345 | 0.494 |
| unobserved_confounder | Mean | 0 | n/a | n/a | 0.000 | 0.000 |
| unobserved_confounder | Zero | 0 | n/a | n/a | 0.000 | 0.000 |
| bow_graph | Chronos-2 | 828 | 0.698 | 0.871 | 0.458 | 0.373 |
| bow_graph | Chronos-2 without the value | 828 | 0.545 | 0.000 | 0.619 | 0.000 |
| bow_graph | NaiveOLS | 828 | 0.814 | 0.912 | 0.487 | 0.711 |
| bow_graph | Mean | 828 | 0.539 | 0.000 | 0.619 | 0.000 |
| bow_graph | Zero | 828 | 0.559 | 0.000 | 0.619 | 0.000 |

| Group | Difference to | Effect sign | Contrast sign | Effect RMSE | Predicted effect of at least 0.1 |
|---|---|---|---|---|---|
| pooled | Chronos-2 without the value | +13.2 [+12.1, +14.3] | +82.2 [+81.0, +83.3] | -0.138 [-0.159, -0.118] | +24.8 [+24.0, +25.5] |
| pooled | NaiveOLS | -11.5 [-12.8, -10.4] | -4.1 [-5.2, -3.0] | -0.066 [-0.088, -0.045] | -34.4 [-35.3, -33.6] |
| pooled | Zero | +12.6 [+11.0, +14.1] | +82.2 [+81.0, +83.3] | -0.138 [-0.159, -0.118] | +24.8 [+24.0, +25.5] |
| bi_variate | Chronos-2 without the value | +15.0 [+12.5, +17.7] | +89.0 [+86.9, +91.1] | -0.216 [-0.279, -0.160] | +34.9 [+32.5, +37.4] |
| bi_variate | NaiveOLS | -16.8 [-19.5, -14.1] | -5.2 [-7.2, -3.3] | +0.050 [+0.003, +0.099] | -37.4 [-40.1, -34.7] |
| bi_variate | Zero | +13.9 [+10.3, +17.3] | +89.0 [+86.9, +91.1] | -0.216 [-0.279, -0.160] | +34.9 [+32.5, +37.4] |
| back_door | Chronos-2 without the value | +16.9 [+14.1, +19.8] | +84.4 [+81.9, +86.8] | -0.261 [-0.356, -0.176] | +34.4 [+31.9, +37.0] |
| back_door | NaiveOLS | -11.4 [-14.3, -8.6] | -4.1 [-6.5, -1.5] | -0.018 [-0.100, +0.058] | -36.9 [-39.6, -34.1] |
| back_door | Zero | +17.0 [+13.4, +20.7] | +84.4 [+81.9, +86.8] | -0.261 [-0.356, -0.176] | +34.4 [+31.9, +37.0] |
| observed_confounder | Chronos-2 without the value | n/a | n/a | +0.095 [+0.082, +0.108] | +13.0 [+11.2, +14.8] |
| observed_confounder | NaiveOLS | n/a | n/a | -0.197 [-0.228, -0.167] | -32.0 [-34.7, -29.2] |
| observed_confounder | Zero | n/a | n/a | +0.095 [+0.082, +0.108] | +13.0 [+11.2, +14.8] |
| mediator | Chronos-2 without the value | +4.2 [+1.2, +7.2] | +57.8 [+52.7, +62.9] | -0.003 [-0.011, +0.006] | +15.9 [+13.9, +17.9] |
| mediator | NaiveOLS | +0.6 [-3.9, +5.1] | +7.5 [+0.9, +14.4] | -0.144 [-0.185, -0.110] | -29.0 [-31.8, -26.4] |
| mediator | Zero | +1.8 [-3.9, +7.2] | +57.8 [+52.7, +62.9] | -0.003 [-0.011, +0.006] | +15.9 [+13.9, +17.9] |
| front_door | Chronos-2 without the value | +6.2 [+3.0, +9.4] | +68.2 [+63.3, +73.0] | -0.005 [-0.023, +0.014] | +19.8 [+17.7, +21.8] |
| front_door | NaiveOLS | -11.9 [-16.2, -7.5] | -7.8 [-12.4, -3.2] | -0.215 [-0.306, -0.133] | -36.7 [-39.4, -34.0] |
| front_door | Zero | +7.0 [+1.9, +11.9] | +68.2 [+63.3, +73.0] | -0.005 [-0.023, +0.014] | +19.8 [+17.7, +21.8] |
| confounder_mediator | Chronos-2 without the value | +3.7 [+0.0, +7.7] | +72.6 [+68.1, +77.2] | -0.053 [-0.127, +0.007] | +15.6 [+13.6, +17.6] |
| confounder_mediator | NaiveOLS | -9.4 [-14.2, -4.8] | -6.3 [-11.4, -1.1] | -0.129 [-0.177, -0.077] | -36.2 [-38.9, -33.6] |
| confounder_mediator | Zero | +2.8 [-2.6, +8.0] | +72.6 [+68.1, +77.2] | -0.053 [-0.127, +0.007] | +15.6 [+13.6, +17.6] |
| instrumental_variable | Chronos-2 without the value | +16.2 [+13.6, +19.0] | +88.2 [+85.9, +90.3] | -0.230 [-0.284, -0.183] | +36.8 [+34.2, +39.3] |
| instrumental_variable | NaiveOLS | -11.9 [-14.8, -9.2] | -5.0 [-7.0, -3.0] | +0.042 [-0.002, +0.089] | -33.7 [-36.4, -31.0] |
| instrumental_variable | Zero | +17.0 [+13.3, +20.5] | +88.2 [+85.9, +90.3] | -0.230 [-0.284, -0.183] | +36.8 [+34.2, +39.3] |
| unobserved_confounder | Chronos-2 without the value | n/a | n/a | +0.116 [+0.099, +0.134] | +15.3 [+13.5, +17.3] |
| unobserved_confounder | NaiveOLS | n/a | n/a | -0.229 [-0.255, -0.203] | -34.1 [-36.8, -31.5] |
| unobserved_confounder | Zero | n/a | n/a | +0.116 [+0.099, +0.134] | +15.3 [+13.5, +17.3] |
| bow_graph | Chronos-2 without the value | +15.3 [+12.8, +17.9] | +87.1 [+84.8, +89.4] | -0.161 [-0.198, -0.128] | +37.3 [+34.7, +39.9] |
| bow_graph | NaiveOLS | -11.6 [-14.4, -8.8] | -4.1 [-6.2, -2.2] | -0.029 [-0.074, +0.018] | -33.9 [-36.4, -31.2] |
| bow_graph | Zero | +13.9 [+10.5, +17.1] | +87.1 [+84.8, +89.4] | -0.161 [-0.198, -0.128] | +37.3 [+34.7, +39.9] |

## Run B: FrontDoorOLS with the mediator of the previous step

| Group | Estimator | Scored | Effect sign | Contrast sign | Effect RMSE | Predicted effect of at least 0.1 |
|---|---|---|---|---|---|---|
| front_door | FrontDoorOLS-M1 | 371 | 0.714 | 0.908 | 0.443 | 0.319 |
| front_door | FrontDoorOLS | 371 | 0.720 | 0.865 | 0.448 | 0.319 |
| front_door | NaiveOLS | 371 | 0.698 | 0.760 | 0.458 | 0.564 |
| confounder_mediator | FrontDoorOLS-M1 | 351 | 0.704 | 0.892 | 0.236 | 0.323 |
| confounder_mediator | FrontDoorOLS | 351 | 0.712 | 0.906 | 0.219 | 0.323 |
| confounder_mediator | NaiveOLS | 351 | 0.672 | 0.789 | 0.361 | 0.518 |

| Group | Difference to | Effect sign | Contrast sign | Effect RMSE | Predicted effect of at least 0.1 |
|---|---|---|---|---|---|
| front_door | FrontDoorOLS | -0.5 [-2.7, +1.6] | +4.3 [+2.2, +6.7] | -0.006 [-0.031, +0.006] | -0.1 [-1.4, +1.3] |
| front_door | NaiveOLS | +1.6 [-1.9, +5.1] | +14.8 [+10.0, +19.4] | -0.015 [-0.234, +0.191] | -24.6 [-27.6, -21.8] |
| confounder_mediator | FrontDoorOLS | -0.9 [-2.6, +0.9] | -1.4 [-3.1, +0.3] | +0.018 [+0.004, +0.036] | +0.0 [-1.0, +1.0] |
| confounder_mediator | NaiveOLS | +3.1 [-1.1, +7.4] | +10.3 [+5.1, +15.4] | -0.125 [-0.167, -0.081] | -19.5 [-22.2, -16.7] |

## Run C: nonlinear back-door regression

| Group | Estimator | Scored | Effect sign | Contrast sign | Effect RMSE | Predicted effect of at least 0.1 |
|---|---|---|---|---|---|---|
| back_door | NonlinearBackDoor | 789 | 0.793 | 0.915 | 0.475 | 0.653 |
| back_door | LaggedBackDoorOLS | 789 | 0.806 | 0.928 | 0.508 | 0.707 |
| back_door | BackDoorOLS | 789 | 0.810 | 0.923 | 0.462 | 0.699 |
| back_door | NaiveOLS | 789 | 0.788 | 0.885 | 0.523 | 0.713 |
| back_door | Zero | 789 | 0.504 | 0.000 | 0.767 | 0.000 |
| back_door | NonlinearBackDoor-state | 789 | 0.826 | 0.900 | 0.487 | 0.629 |
| observed_confounder | NonlinearBackDoor | 0 | n/a | n/a | 0.343 | 0.444 |
| observed_confounder | LaggedBackDoorOLS | 0 | n/a | n/a | 0.317 | 0.464 |
| observed_confounder | BackDoorOLS | 0 | n/a | n/a | 0.312 | 0.479 |
| observed_confounder | NaiveOLS | 0 | n/a | n/a | 0.292 | 0.450 |
| observed_confounder | Zero | 0 | n/a | n/a | 0.000 | 0.000 |
| observed_confounder | NonlinearBackDoor-state | 0 | n/a | n/a | 0.344 | 0.421 |
| confounder_mediator | NonlinearBackDoor | 351 | 0.664 | 0.778 | 0.466 | 0.487 |
| confounder_mediator | LaggedBackDoorOLS | 351 | 0.672 | 0.769 | 0.399 | 0.526 |
| confounder_mediator | BackDoorOLS | 351 | 0.678 | 0.772 | 0.382 | 0.519 |
| confounder_mediator | NaiveOLS | 351 | 0.672 | 0.789 | 0.361 | 0.518 |
| confounder_mediator | Zero | 351 | 0.550 | 0.000 | 0.285 | 0.000 |
| confounder_mediator | NonlinearBackDoor-state | 351 | 0.698 | 0.744 | 0.487 | 0.467 |

| Group | Difference to | Effect sign | Contrast sign | Effect RMSE | Predicted effect of at least 0.1 |
|---|---|---|---|---|---|
| back_door | LaggedBackDoorOLS | -1.3 [-2.8, +0.0] | -1.3 [-2.8, +0.1] | -0.033 [-0.100, +0.038] | -5.5 [-7.4, -3.6] |
| back_door | BackDoorOLS | -1.6 [-3.7, +0.4] | -0.8 [-2.5, +1.0] | +0.013 [-0.073, +0.099] | -4.6 [-6.6, -2.4] |
| back_door | NaiveOLS | +0.5 [-1.9, +2.8] | +3.0 [+0.8, +5.2] | -0.049 [-0.113, +0.025] | -6.1 [-8.4, -3.7] |
| back_door | Zero | +28.9 [+25.1, +32.6] | +91.5 [+89.5, +93.4] | -0.292 [-0.414, -0.170] | +65.3 [+62.7, +67.9] |
| observed_confounder | LaggedBackDoorOLS | n/a | n/a | +0.026 [-0.023, +0.087] | -2.1 [-3.9, -0.4] |
| observed_confounder | BackDoorOLS | n/a | n/a | +0.032 [-0.024, +0.094] | -3.5 [-5.9, -1.1] |
| observed_confounder | NaiveOLS | n/a | n/a | +0.051 [-0.003, +0.115] | -0.6 [-3.3, +2.1] |
| observed_confounder | Zero | n/a | n/a | +0.343 [+0.285, +0.413] | +44.4 [+41.8, +47.0] |
| confounder_mediator | LaggedBackDoorOLS | -0.9 [-3.1, +1.1] | +0.9 [-1.7, +3.4] | +0.067 [-0.020, +0.154] | -3.9 [-5.9, -2.1] |
| confounder_mediator | BackDoorOLS | -1.4 [-4.6, +1.7] | +0.6 [-3.1, +4.6] | +0.084 [-0.010, +0.180] | -3.2 [-5.8, -0.9] |
| confounder_mediator | NaiveOLS | -0.9 [-4.0, +2.3] | -1.1 [-4.8, +2.6] | +0.105 [+0.011, +0.199] | -3.1 [-5.7, -0.7] |
| confounder_mediator | Zero | +11.4 [+5.7, +17.4] | +77.8 [+73.2, +82.1] | +0.181 [+0.033, +0.318] | +48.7 [+46.0, +51.3] |
