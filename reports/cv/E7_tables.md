# E7 auto-generated tables (folds hash `23886db1ec86`, chip config `4e2e26cf8801`)

Runtime 870s; 2700 XGBoost fits (6 candidates x (5 inner + 1 refit) x 5 targets x 15 outer folds). Inner folds identical to E4: True. Candidate predictions bit-identical to saved E4/E6 runs: {'F0': True, 'F1': True, 'F2': True, 'F3': True, 'F4': True, 'F5': True}. Selections reproduced from saved E4/E6 inner RMSEs: True.

## Candidates

| | n_features | chip_group |
|---|---|---|
| F0 | 29 | None |
| F1 | 50 | dist |
| F2 | 49 | bright |
| F3 | 40 | spatial |
| F4 | 81 | combined |
| F5 | 80 | combined_unmasked |

## Pooled OOF RMSE (mean over seeds)

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| E4 (29 base) | 1.0103 | 0.9300 | 0.9960 | 0.6286 | 1.0125 | 0.9155 |
| E6 combined masked | 1.0055 | 0.9488 | 0.9943 | 0.6227 | 0.8642 | 0.8871 |
| E6 combined unmasked | 1.0085 | 0.9445 | 0.9971 | 0.6126 | 0.8583 | 0.8842 |
| E7 per-target selected | 1.0044 | 0.9390 | 0.9914 | 0.6193 | 0.8627 | 0.8834 |

## Std over seeds

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| E4 (29 base) | 0.0041 | 0.0045 | 0.0018 | 0.0061 | 0.0086 | 0.0016 |
| E6 combined masked | 0.0042 | 0.0116 | 0.0021 | 0.0033 | 0.0320 | 0.0039 |
| E6 combined unmasked | 0.0037 | 0.0157 | 0.0034 | 0.0045 | 0.0366 | 0.0033 |
| E7 per-target selected | 0.0065 | 0.0076 | 0.0029 | 0.0091 | 0.0371 | 0.0054 |

## Pooled MCRMSE per seed

| | 0 | 1 | 2 |
|---|---|---|---|
| E4 (29 base) | 0.9133 | 0.9159 | 0.9172 |
| E6 combined masked | 0.8818 | 0.8911 | 0.8884 |
| E6 combined unmasked | 0.8807 | 0.8886 | 0.8833 |
| E7 per-target selected | 0.8758 | 0.8884 | 0.8858 |

## Fold-paired mean delta (negative = E7 better)

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| E7 vs E4 | -0.0063 | 0.0085 | -0.0046 | -0.0098 | -0.1416 | -0.0308 |
| E7 vs E6d | -0.0010 | -0.0107 | -0.0024 | -0.0036 | -0.0022 | -0.0040 |
| E7 vs E6e | -0.0045 | -0.0072 | -0.0050 | 0.0065 | 0.0048 | -0.0011 |

## Folds where E7 is better

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| E7 vs E4 | 10/15 | 3/15 | 11/15 | 10/15 | 14/15 | 15/15 |
| E7 vs E6d | 7/15 | 10/15 | 10/15 | 10/15 | 8/15 | 11/15 |
| E7 vs E6e | 12/15 | 7/15 | 11/15 | 0/15 | 1/15 | 9/15 |

## Folds where E7 is worse

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| E7 vs E4 | 1/15 | 7/15 | 2/15 | 4/15 | 1/15 | 0/15 |
| E7 vs E6d | 6/15 | 5/15 | 5/15 | 4/15 | 3/15 | 4/15 |
| E7 vs E6e | 2/15 | 6/15 | 4/15 | 4/15 | 4/15 | 6/15 |

## Outer-fold MCRMSE

| | E7 | E4 | E6d | E6e | E7_minus_E4 | E7_minus_E6d | E7_minus_E6e |
|---|---|---|---|---|---|---|---|
| (0, 0) | 1.0094 | 1.0719 | 1.0147 | 1.0075 | -0.0625 | -0.0053 | 0.0019 |
| (0, 1) | 0.8102 | 0.8477 | 0.8196 | 0.8207 | -0.0375 | -0.0094 | -0.0105 |
| (0, 2) | 0.8279 | 0.8339 | 0.8342 | 0.8305 | -0.0060 | -0.0063 | -0.0026 |
| (0, 3) | 0.8407 | 0.8961 | 0.8523 | 0.8490 | -0.0554 | -0.0116 | -0.0084 |
| (0, 4) | 0.8460 | 0.8706 | 0.8452 | 0.8542 | -0.0245 | 0.0009 | -0.0082 |
| (1, 0) | 0.8063 | 0.8297 | 0.8111 | 0.8113 | -0.0234 | -0.0048 | -0.0050 |
| (1, 1) | 0.9191 | 0.9466 | 0.9055 | 0.9170 | -0.0275 | 0.0136 | 0.0021 |
| (1, 2) | 0.8749 | 0.9277 | 0.8901 | 0.8775 | -0.0528 | -0.0151 | -0.0026 |
| (1, 3) | 0.9490 | 0.9532 | 0.9486 | 0.9400 | -0.0042 | 0.0004 | 0.0090 |
| (1, 4) | 0.8536 | 0.8758 | 0.8650 | 0.8577 | -0.0222 | -0.0114 | -0.0041 |
| (2, 0) | 0.8717 | 0.8907 | 0.8736 | 0.8683 | -0.0190 | -0.0019 | 0.0034 |
| (2, 1) | 0.7830 | 0.8083 | 0.7925 | 0.7847 | -0.0253 | -0.0095 | -0.0017 |
| (2, 2) | 0.8922 | 0.9249 | 0.8933 | 0.8926 | -0.0327 | -0.0010 | -0.0004 |
| (2, 3) | 0.9472 | 1.0075 | 0.9496 | 0.9435 | -0.0604 | -0.0024 | 0.0037 |
| (2, 4) | 0.8954 | 0.9036 | 0.8909 | 0.8881 | -0.0082 | 0.0045 | 0.0073 |

## Selection frequency (15 outer folds per target)

| | F0 | F1 | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|---|
| t_ch4 | 4 | 9 | 0 | 1 | 1 | 0 |
| t_no2 | 5 | 0 | 2 | 6 | 0 | 2 |
| t_co | 2 | 0 | 0 | 13 | 0 | 0 |
| t_aai | 1 | 1 | 1 | 0 | 1 | 11 |
| t_firms | 0 | 0 | 0 | 1 | 4 | 10 |

## Selection stability

| | modal_set | modal_share | n_distinct_sets | entropy_bits | modal_seed0 | modal_seed1 | modal_seed2 |
|---|---|---|---|---|---|---|---|
| t_ch4 | F1 | 0.600 | 4 | 1.472 | F1 | F1 | F0 |
| t_no2 | F3 | 0.400 | 4 | 1.832 | F3 | F0 | F3 |
| t_co | F3 | 0.867 | 2 | 0.567 | F3 | F3 | F3 |
| t_aai | F5 | 0.733 | 5 | 1.370 | F5 | F5 | F5 |
| t_firms | F5 | 0.667 | 3 | 1.159 | F5 | F5 | F5 |

## Inner RMSE margins (median): best vs runner-up, best vs F0

| | inner_margin | inner_gain_vs_F0 |
|---|---|---|
| t_aai | 0.0066 | 0.0216 |
| t_ch4 | 0.0012 | 0.0041 |
| t_co | 0.0032 | 0.0034 |
| t_firms | 0.0111 | 0.1324 |
| t_no2 | 0.0038 | 0.0021 |

## Selected set per (seed, fold)

| | t_ch4 | t_no2 | t_co | t_aai | t_firms |
|---|---|---|---|---|---|
| (0, 0) | F1 | F3 | F0 | F2 | F5 |
| (0, 1) | F1 | F0 | F3 | F5 | F5 |
| (0, 2) | F1 | F5 | F3 | F5 | F4 |
| (0, 3) | F1 | F3 | F0 | F1 | F5 |
| (0, 4) | F1 | F2 | F3 | F5 | F4 |
| (1, 0) | F1 | F3 | F3 | F5 | F5 |
| (1, 1) | F3 | F0 | F3 | F5 | F5 |
| (1, 2) | F0 | F0 | F3 | F5 | F5 |
| (1, 3) | F1 | F3 | F3 | F5 | F4 |
| (1, 4) | F1 | F0 | F3 | F5 | F5 |
| (2, 0) | F1 | F5 | F3 | F5 | F3 |
| (2, 1) | F0 | F3 | F3 | F5 | F5 |
| (2, 2) | F0 | F2 | F3 | F4 | F5 |
| (2, 3) | F4 | F0 | F3 | F0 | F5 |
| (2, 4) | F0 | F3 | F3 | F5 | F4 |

## Gain share by feature group in the selected models (mean of 15)

| | base | bright | dist | spatial | unmasked |
|---|---|---|---|---|---|
| t_ch4 | 0.641 | 0.009 | 0.326 | 0.024 | 0.000 |
| t_no2 | 0.825 | 0.042 | 0.000 | 0.071 | 0.062 |
| t_co | 0.869 | 0.000 | 0.000 | 0.131 | 0.000 |
| t_aai | 0.583 | 0.008 | 0.051 | 0.018 | 0.340 |
| t_firms | 0.227 | 0.030 | 0.048 | 0.353 | 0.341 |

## Top-5 features by gain share in the selected models

| | top features |
|---|---|
| t_ch4 | slope (0.048), ohi (0.041), awei (0.038), bi (0.036), dist_b11_clr_iqr (0.036) |
| t_no2 | wind_speed (0.136), elevation (0.097), savi (0.076), slope (0.058), temperature (0.057) |
| t_co | slope (0.126), elevation (0.122), wind_speed (0.055), b11_mean (0.051), awei (0.047) |
| t_aai | dist_b12_all_mean (0.196), b12_mean (0.135), bi (0.118), solar_rad (0.040), precipitation (0.039) |
| t_firms | spat_hot_largest_px (0.110), dist_ratio_all_max (0.100), spat_b12bright_nregions (0.085), bright_b12_ge1.2_frac_all (0.059), spat_hot_nregions (0.046) |

## OOF correlation: overall / between-site / within-site

| | ('E4', 'corr') | ('E4', 'corr_between_site') | ('E4', 'corr_within_site') | ('E7', 'corr') | ('E7', 'corr_between_site') | ('E7', 'corr_within_site') |
|---|---|---|---|---|---|---|
| t_ch4 | -0.057 | -0.041 | 0.008 | 0.026 | 0.064 | 0.058 |
| t_no2 | 0.371 | 0.337 | 0.349 | 0.346 | 0.312 | 0.332 |
| t_co | 0.107 | 0.088 | 0.057 | 0.141 | 0.166 | 0.066 |
| t_aai | 0.778 | 0.853 | 0.555 | 0.786 | 0.856 | 0.588 |
| t_firms | -0.048 | -0.042 | 0.036 | 0.515 | 0.745 | 0.149 |

## Per-site RMSE change, E7 vs E4 (seeds pooled; each site unseen when evaluated)

| | sites_better | sites_worse | median_site_delta |
|---|---|---|---|
| t_ch4 | 46.000 | 30.000 | -0.004 |
| t_no2 | 39.000 | 39.000 | 0.000 |
| t_co | 38.000 | 43.000 | 0.001 |
| t_aai | 48.000 | 33.000 | -0.006 |
| t_firms | 62.000 | 19.000 | -0.123 |

## Exclusion check (sites with largest E6/E7 t_firms gain removed)

| | E4 MCRMSE | E7 MCRMSE | delta |
|---|---|---|---|
| exclude top-0 t_firms-gain sites | 0.9155 | 0.8834 | -0.0321 |
| exclude top-3 t_firms-gain sites | 0.8718 | 0.8579 | -0.0140 |
| exclude top-10 t_firms-gain sites | 0.8558 | 0.8536 | -0.0021 |
