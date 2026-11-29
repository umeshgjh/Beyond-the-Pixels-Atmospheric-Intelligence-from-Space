# Auto-generated CV comparison (folds hash `23886db1ec86`)

## Pooled OOF RMSE (mean over 3 seeds)

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| train_mean | 1.0117 | 1.0052 | 1.0046 | 1.0100 | 1.0168 | 1.0097 |
| E1_lgbm_all | 1.0497 | 0.9399 | 1.0255 | 0.6300 | 1.0692 | 0.9429 |
| E2_lgbm_no_site_const | 1.0608 | 0.9347 | 1.0238 | 0.6277 | 1.0703 | 0.9435 |
| E3_xgb_all | 1.0498 | 0.9319 | 1.0152 | 0.6284 | 1.0691 | 0.9389 |

## Pooled OOF RMSE, std over seeds

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| train_mean | 0.0038 | 0.0035 | 0.0015 | 0.0045 | 0.0045 | 0.0017 |
| E1_lgbm_all | 0.0137 | 0.0096 | 0.0167 | 0.0067 | 0.0218 | 0.0028 |
| E2_lgbm_no_site_const | 0.0109 | 0.0063 | 0.0051 | 0.0054 | 0.0114 | 0.0044 |
| E3_xgb_all | 0.0132 | 0.0052 | 0.0028 | 0.0068 | 0.0226 | 0.0031 |

## Pooled OOF MCRMSE per seed

| | 0 | 1 | 2 |
|---|---|---|---|
| train_mean | 1.0088 | 1.0081 | 1.0121 |
| E1_lgbm_all | 0.9390 | 0.9442 | 0.9455 |
| E2_lgbm_no_site_const | 0.9384 | 0.9429 | 0.9491 |
| E3_xgb_all | 0.9373 | 0.9432 | 0.9362 |

## Fold-level mean (15 folds)

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| train_mean | 1.0140 | 0.9948 | 0.9959 | 1.0011 | 0.9846 | 0.9981 |
| E1_lgbm_all | 1.0529 | 0.9313 | 1.0177 | 0.6289 | 1.0367 | 0.9335 |
| E2_lgbm_no_site_const | 1.0636 | 0.9260 | 1.0179 | 0.6266 | 1.0454 | 0.9359 |
| E3_xgb_all | 1.0528 | 0.9234 | 1.0096 | 0.6274 | 1.0371 | 0.9301 |

## Fold-level std (15 folds)

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| train_mean | 0.0838 | 0.1910 | 0.1522 | 0.1451 | 0.2524 | 0.0867 |
| E1_lgbm_all | 0.0701 | 0.1695 | 0.1468 | 0.0471 | 0.2560 | 0.0585 |
| E2_lgbm_no_site_const | 0.0620 | 0.1763 | 0.1389 | 0.0464 | 0.2255 | 0.0636 |
| E3_xgb_all | 0.0755 | 0.1714 | 0.1355 | 0.0461 | 0.2541 | 0.0585 |

## E1_lgbm_all vs train_mean (fold-paired, negative = better)

| | mean_delta | std_delta | folds_better |
|---|---|---|---|
| rmse_t_ch4 | 0.0390 | 0.0324 | 1/15 |
| rmse_t_no2 | -0.0635 | 0.0553 | 13/15 |
| rmse_t_co | 0.0218 | 0.0481 | 5/15 |
| rmse_t_aai | -0.3721 | 0.1375 | 15/15 |
| rmse_t_firms | 0.0521 | 0.1114 | 7/15 |
| mcrmse | -0.0646 | 0.0362 | 14/15 |

## E2_lgbm_no_site_const vs train_mean (fold-paired, negative = better)

| | mean_delta | std_delta | folds_better |
|---|---|---|---|
| rmse_t_ch4 | 0.0496 | 0.0421 | 2/15 |
| rmse_t_no2 | -0.0687 | 0.0472 | 14/15 |
| rmse_t_co | 0.0220 | 0.0377 | 7/15 |
| rmse_t_aai | -0.3745 | 0.1377 | 15/15 |
| rmse_t_firms | 0.0609 | 0.0999 | 4/15 |
| mcrmse | -0.0621 | 0.0335 | 15/15 |

## E3_xgb_all vs train_mean (fold-paired, negative = better)

| | mean_delta | std_delta | folds_better |
|---|---|---|---|
| rmse_t_ch4 | 0.0388 | 0.0342 | 1/15 |
| rmse_t_no2 | -0.0714 | 0.0568 | 13/15 |
| rmse_t_co | 0.0137 | 0.0460 | 6/15 |
| rmse_t_aai | -0.3736 | 0.1368 | 15/15 |
| rmse_t_firms | 0.0526 | 0.1125 | 7/15 |
| mcrmse | -0.0680 | 0.0371 | 14/15 |

## E2 vs E1 (fold-paired, negative = E2 better)

| | mean_delta | std_delta | folds_better |
|---|---|---|---|
| rmse_t_ch4 | 0.0107 | 0.0202 | 4/15 |
| rmse_t_no2 | -0.0052 | 0.0324 | 8/15 |
| rmse_t_co | 0.0002 | 0.0394 | 5/15 |
| rmse_t_aai | -0.0024 | 0.0109 | 8/15 |
| rmse_t_firms | 0.0088 | 0.0506 | 5/15 |
| mcrmse | 0.0024 | 0.0129 | 7/15 |

## E1_lgbm_all: top-5 gain share per target (avg over 15 fits)

| | top features |
|---|---|
| t_ch4 | slope (0.07), ohi (0.06), awei (0.06), nmdi (0.06), bi (0.05) |
| t_no2 | wind_speed (0.14), elevation (0.11), savi (0.08), temperature (0.07), awei (0.07) |
| t_co | elevation (0.14), slope (0.13), wind_speed (0.06), b11_mean (0.06), ohi (0.05) |
| t_aai | b12_mean (0.28), bi (0.16), b11_mean (0.11), solar_rad (0.05), humidity (0.05) |
| t_firms | slope (0.12), temperature (0.07), ohi (0.07), awei (0.07), elevation (0.07) |

## E2_lgbm_no_site_const: top-5 gain share per target (avg over 15 fits)

| | top features |
|---|---|
| t_ch4 | awei (0.07), nmdi (0.06), ohi (0.06), bi (0.06), b12_mean (0.05) |
| t_no2 | wind_speed (0.16), temperature (0.10), savi (0.09), awei (0.08), b11_mean (0.04) |
| t_co | wind_speed (0.09), b11_mean (0.08), awei (0.07), temperature (0.07), ohi (0.05) |
| t_aai | b12_mean (0.30), bi (0.15), b11_mean (0.10), solar_rad (0.05), humidity (0.04) |
| t_firms | awei (0.10), ohi (0.08), temperature (0.08), bi (0.07), nmdi (0.06) |

## E3_xgb_all: top-5 gain share per target (avg over 15 fits)

| | top features |
|---|---|
| t_ch4 | slope (0.07), ohi (0.06), awei (0.06), nmdi (0.06), bi (0.05) |
| t_no2 | wind_speed (0.14), elevation (0.11), savi (0.09), awei (0.07), temperature (0.07) |
| t_co | slope (0.13), elevation (0.13), wind_speed (0.06), b11_mean (0.06), awei (0.05) |
| t_aai | b12_mean (0.31), bi (0.16), b11_mean (0.09), solar_rad (0.05), humidity (0.04) |
| t_firms | slope (0.12), awei (0.08), temperature (0.07), ohi (0.07), elevation (0.07) |
