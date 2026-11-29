# E6 auto-generated tables (folds hash `23886db1ec86`, chip config `4e2e26cf8801`)

Runtimes (s): {'E6a_dist': 119.6, 'E6b_bright': 129.9, 'E6c_spatial': 121.8, 'E6d_combined': 154.1, 'E6e_combined_unmasked': 152.7}. Inner folds identical to E4: {'E6a_dist': True, 'E6b_bright': True, 'E6c_spatial': True, 'E6d_combined': True, 'E6e_combined_unmasked': True}.

## Pooled OOF RMSE after nested shrinkage (mean over 3 seeds)

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| E4 reference (29 base) | 1.0103 | 0.9300 | 0.9960 | 0.6286 | 1.0125 | 0.9155 |
| + B11/B12 distribution | 1.0028 | 0.9453 | 0.9972 | 0.6244 | 0.9812 | 0.9102 |
| + bright-pixel | 1.0103 | 0.9431 | 0.9945 | 0.6237 | 0.9112 | 0.8966 |
| + spatial | 1.0118 | 0.9270 | 0.9912 | 0.6262 | 0.9167 | 0.8946 |
| + combined | 1.0055 | 0.9488 | 0.9943 | 0.6227 | 0.8642 | 0.8871 |
| + combined, unmasked | 1.0085 | 0.9445 | 0.9971 | 0.6126 | 0.8583 | 0.8842 |

## Std over seeds

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| E4 reference (29 base) | 0.0041 | 0.0045 | 0.0018 | 0.0061 | 0.0086 | 0.0016 |
| + B11/B12 distribution | 0.0053 | 0.0123 | 0.0003 | 0.0028 | 0.0194 | 0.0026 |
| + bright-pixel | 0.0033 | 0.0141 | 0.0012 | 0.0068 | 0.0188 | 0.0012 |
| + spatial | 0.0051 | 0.0052 | 0.0029 | 0.0029 | 0.0215 | 0.0043 |
| + combined | 0.0042 | 0.0116 | 0.0021 | 0.0033 | 0.0320 | 0.0039 |
| + combined, unmasked | 0.0037 | 0.0157 | 0.0034 | 0.0045 | 0.0366 | 0.0033 |

## Change vs E4 (pooled; negative = better)

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| + B11/B12 distribution | -0.0076 | 0.0153 | 0.0012 | -0.0042 | -0.0314 | -0.0053 |
| + bright-pixel | -0.0000 | 0.0131 | -0.0015 | -0.0048 | -0.1014 | -0.0189 |
| + spatial | 0.0014 | -0.0029 | -0.0047 | -0.0023 | -0.0958 | -0.0209 |
| + combined | -0.0048 | 0.0188 | -0.0017 | -0.0058 | -0.1484 | -0.0284 |
| + combined, unmasked | -0.0018 | 0.0145 | 0.0011 | -0.0160 | -0.1542 | -0.0313 |

## Raw (unshrunk) pooled OOF RMSE

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| E4 reference (29 base) | 1.0498 | 0.9319 | 1.0152 | 0.6284 | 1.0691 | 0.9389 |
| + B11/B12 distribution | 1.0179 | 0.9494 | 1.0108 | 0.6248 | 0.9702 | 0.9146 |
| + bright-pixel | 1.0394 | 0.9446 | 1.0091 | 0.6232 | 0.8944 | 0.9021 |
| + spatial | 1.0495 | 0.9241 | 1.0014 | 0.6275 | 0.8978 | 0.9001 |
| + combined | 1.0261 | 0.9517 | 1.0049 | 0.6228 | 0.8466 | 0.8904 |
| + combined, unmasked | 1.0331 | 0.9455 | 1.0090 | 0.6120 | 0.8429 | 0.8885 |

## Fold-paired vs E4: mean delta (15 outer folds)

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| + B11/B12 distribution | -0.0077 | 0.0160 | 0.0008 | -0.0047 | -0.0330 | -0.0057 |
| + bright-pixel | -0.0002 | 0.0135 | -0.0019 | -0.0051 | -0.0946 | -0.0177 |
| + spatial | 0.0011 | -0.0032 | -0.0050 | -0.0024 | -0.0884 | -0.0196 |
| + combined | -0.0053 | 0.0192 | -0.0023 | -0.0062 | -0.1394 | -0.0268 |
| + combined, unmasked | -0.0019 | 0.0157 | 0.0004 | -0.0163 | -0.1464 | -0.0297 |

## Fold-paired vs E4: std of delta

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| + B11/B12 distribution | 0.0059 | 0.0226 | 0.0070 | 0.0198 | 0.0434 | 0.0085 |
| + bright-pixel | 0.0059 | 0.0256 | 0.0064 | 0.0170 | 0.0663 | 0.0129 |
| + spatial | 0.0080 | 0.0140 | 0.0059 | 0.0141 | 0.0760 | 0.0160 |
| + combined | 0.0085 | 0.0200 | 0.0102 | 0.0243 | 0.0957 | 0.0179 |
| + combined, unmasked | 0.0067 | 0.0290 | 0.0108 | 0.0226 | 0.0963 | 0.0185 |

## Fold-paired vs E4: folds better

| | rmse_t_ch4 | rmse_t_no2 | rmse_t_co | rmse_t_aai | rmse_t_firms | mcrmse |
|---|---|---|---|---|---|---|
| + B11/B12 distribution | 14/15 | 3/15 | 6/15 | 8/15 | 12/15 | 12/15 |
| + bright-pixel | 8/15 | 2/15 | 8/15 | 9/15 | 14/15 | 14/15 |
| + spatial | 7/15 | 9/15 | 12/15 | 10/15 | 13/15 | 13/15 |
| + combined | 11/15 | 1/15 | 8/15 | 9/15 | 14/15 | 14/15 |
| + combined, unmasked | 8/15 | 5/15 | 8/15 | 11/15 | 14/15 | 15/15 |

## Median selected alpha per target

| | t_ch4 | t_no2 | t_co | t_aai | t_firms |
|---|---|---|---|---|---|
| E4 reference (29 base) | 0.20 | 0.70 | 0.40 | 1.00 | 0.15 |
| + B11/B12 distribution | 0.35 | 0.70 | 0.35 | 0.95 | 0.55 |
| + bright-pixel | 0.20 | 0.70 | 0.45 | 1.00 | 0.80 |
| + spatial | 0.10 | 0.75 | 0.50 | 1.00 | 0.85 |
| + combined | 0.25 | 0.70 | 0.45 | 1.00 | 1.00 |
| + combined, unmasked | 0.15 | 0.75 | 0.45 | 0.95 | 1.00 |

## Share of outer-model gain from chip features (mean over 15 refits)

| | t_ch4 | t_no2 | t_co | t_aai | t_firms |
|---|---|---|---|---|---|
| + B11/B12 distribution | 0.496 | 0.414 | 0.342 | 0.347 | 0.564 |
| + bright-pixel | 0.346 | 0.290 | 0.228 | 0.105 | 0.549 |
| + spatial | 0.250 | 0.156 | 0.151 | 0.055 | 0.581 |
| + combined | 0.619 | 0.481 | 0.426 | 0.386 | 0.793 |
| + combined, unmasked | 0.597 | 0.499 | 0.434 | 0.485 | 0.781 |

## Top-3 chip features by gain share per target

| | t_ch4 | t_no2 | t_co | t_aai | t_firms |
|---|---|---|---|---|---|
| + B11/B12 distribution | dist_b11_clr_iqr (0.055), dist_b12_clr_skew (0.048), dist_ratio_clr_max (0.037) | dist_b12_clr_std (0.052), dist_b11_clr_max (0.039), dist_ratio_clr_max (0.038) | dist_ratio_clr_max (0.036), dist_ratio_clr_p99 (0.029), dist_b11_clr_iqr (0.025) | dist_b12_clr_mean (0.149), dist_b12_clr_p90 (0.038), dist_b11_clr_min (0.030) | dist_ratio_clr_max (0.194), dist_ratio_clr_p99 (0.045), dist_b12_clr_max (0.044) |
| + bright-pixel | bright_b11_ge0.4_frac_clr (0.036), bright_b12_nearsat_count_all (0.032), bright_b11_ge0.6_frac_clr (0.032) | bright_b11_ge0.4_frac_clr (0.085), bright_b12_ge0.4_frac_clr (0.064), bright_b11_ge0.6_frac_clr (0.021) | bright_b12_ge0.4_frac_clr (0.032), bright_b11_ge0.4_frac_clr (0.032), bright_hot_clear_share (0.026) | bright_b12_ge0.4_frac_clr (0.019), bright_b11_ge0.4_frac_clr (0.019), bright_b11_ge0.6_frac_clr (0.010) | bright_b12_nearsat_count_all (0.198), bright_hot_clear_share (0.064), bright_hot_count_clr (0.040) |
| + spatial | spat_b12bright_top1pct_excess_share (0.051), spat_b12bright_dispersion (0.040), spat_hot_largest_px (0.027) | spat_b12bright_centroid_dist (0.032), spat_b12bright_top1pct_excess_share (0.024), spat_hot_nregions (0.023) | spat_b12bright_top1pct_excess_share (0.034), spat_b12bright_centroid_dist (0.020), spat_b12bright_clear_share (0.017) | spat_b12bright_top1pct_excess_share (0.010), spat_b12bright_centroid_dist (0.009), spat_hot_mean_px (0.007) | spat_hot_largest_px (0.158), spat_b12bright_nregions (0.154), spat_b12bright_largest_px (0.057) |
| + combined | dist_b11_clr_iqr (0.037), dist_b12_clr_skew (0.027), dist_ratio_clr_max (0.027) | dist_b12_clr_std (0.043), bright_b11_ge0.4_frac_clr (0.032), dist_ratio_clr_max (0.031) | dist_ratio_clr_max (0.029), dist_ratio_clr_p50 (0.020), dist_ratio_clr_p99 (0.019) | dist_b12_clr_mean (0.148), dist_b12_clr_p90 (0.032), dist_b11_clr_min (0.029) | spat_hot_largest_px (0.139), dist_ratio_clr_max (0.112), spat_b12bright_nregions (0.110) |
| + combined, unmasked | dist_ratio_all_max (0.040), dist_b11_all_iqr (0.037), dist_b12_all_skew (0.029) | dist_b12_all_std (0.066), dist_ratio_all_max (0.031), bright_b11_ge0.4_frac_all (0.031) | dist_ratio_all_max (0.037), dist_ratio_all_p99 (0.029), dist_ratio_all_p50 (0.024) | dist_b12_all_mean (0.265), dist_b11_all_min (0.037), dist_b11_all_mean (0.033) | dist_ratio_all_max (0.136), bright_b12_ge1.2_frac_all (0.097), spat_hot_largest_px (0.087) |

## Median between-site variance share of each chip group (from quality report)

| | median_between_site_share |
|---|---|
| + B11/B12 distribution | 0.794 |
| + bright-pixel | 0.162 |
| + spatial | 0.497 |
| + combined | 0.514 |
| + combined, unmasked | 0.533 |

## Site generalisation: OOF correlation, E4 vs E6d_combined (mean of seeds)

| | ('E4', 'corr') | ('E4', 'corr_between_site') | ('E4', 'corr_within_site') | ('E6d_combined', 'corr') | ('E6d_combined', 'corr_between_site') | ('E6d_combined', 'corr_within_site') |
|---|---|---|---|---|---|---|
| t_ch4 | -0.057 | -0.041 | 0.008 | -0.009 | 0.068 | 0.051 |
| t_no2 | 0.371 | 0.337 | 0.349 | 0.320 | 0.247 | 0.317 |
| t_co | 0.107 | 0.088 | 0.057 | 0.114 | 0.125 | 0.060 |
| t_aai | 0.778 | 0.853 | 0.555 | 0.783 | 0.853 | 0.584 |
| t_firms | -0.048 | -0.042 | 0.036 | 0.512 | 0.727 | 0.153 |

## Per-site RMSE change, E6d_combined vs E4 (81 unseen-site evaluations, seeds pooled)

| | sites_better | sites_worse | n_sites | median_site_delta | share_of_total_SSE_gain_from_top3_sites |
|---|---|---|---|---|---|
| t_ch4 | 41.000 | 35.000 | 76.000 | -0.001 | 0.865 |
| t_no2 | 45.000 | 36.000 | 81.000 | -0.005 | nan |
| t_co | 42.000 | 39.000 | 81.000 | -0.001 | 2.298 |
| t_aai | 44.000 | 37.000 | 81.000 | -0.006 | 1.406 |
| t_firms | 63.000 | 18.000 | 81.000 | -0.102 | 0.651 |
