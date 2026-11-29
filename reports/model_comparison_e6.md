# OBSCURA E6: pixel-level and spatial SWIR features from the Sentinel-2 chips

*2026-11-27 · Extraction: `uv run python scripts/extract_chip_features.py` (~65 s, cached) · Experiments: `uv run python scripts/run_e6_chip_features.py` (~11 min) · Robustness: `uv run python scripts/e6_robustness.py`*
*Full tables: [`reports/cv/E6_tables.md`](cv/E6_tables.md) · Feature quality: [`reports/e6_chip_feature_quality.md`](e6_chip_feature_quality.md) · Earlier: [E1–E3](model_comparison.md), [E4](model_comparison_e4.md), [E5](model_comparison_e5.md)*
*Tabular models only (XGBoost + E4 nested shrinkage). No deep learning, no test labels, no attempt to identify test facilities.*

> **About the features.** Every feature here is a statistic of Sentinel-2 **short-wave infrared surface reflectance** (B11 at 1.6 µm, B12 at 2.2 µm). None of it is a thermal or temperature measurement. Very hot sources such as gas flares can raise SWIR reflectance, especially B12 relative to B11. So can bright roofs and storage tanks, bare soil, clouds and sensor saturation. "SWIR-anomaly candidate" below means only *B12 ≥ 0.8 and B12/B11 ≥ 1.2*, a reflectance pattern consistent with, but not proof of, a hot source.

## TL;DR

- **The chip features substantially improve `t_firms`.** The combined chip set lowers `t_firms` RMSE from **1.0125 (E4) to 0.864**, about 15% lower, and it is better in **14 of 15** outer folds. It is the first model to beat the train mean on `t_firms` by a meaningful margin; E4 and E5 only matched it.
- **Overall MCRMSE improves from 0.9155 to 0.8871** with the combined masked set, better in 14 of 15 folds. The unmasked combined set scores **0.8842**, better in 15 of 15.
  - Feature groups and inner-CV shrinkage were fixed in advance; every threshold and α was chosen without outer labels.
  - The five feature sets are reported side by side. Picking the best of them after seeing these results would be a selection on outer folds, so no single "winner" score is claimed.
- **The `t_firms` gain comes mostly from recognising which kind of facility is active at unseen sites, not from predicting dates.**
  - The OOF correlation between site means jumps from −0.04 to **0.73**. Within-site correlation rises only from 0.04 to 0.15.
  - The top features (largest SWIR-anomaly region, maximum B12/B11 ratio, number of bright B12 regions) correlate with site activity at Spearman 0.44–0.60 between sites but only 0.00–0.17 within sites.
- **The gain generalises across unseen sites but is concentrated.**
  - 63 of 81 sites improve, including the 31 never-active sites, where RMSE falls from 0.460 to 0.389.
  - The 3 sites with the largest gains, all persistently active, account for about 65% of the reduction in squared error.
  - Excluding those 3, the gain is −0.064; excluding the top 10, it is −0.006.
- **Other targets barely change, and `t_no2` gets worse.**
  - `t_no2` worsens by +0.013 to +0.019 with distribution or bright-pixel features (better in only 1–3 of 15 folds), probably from overfitting the extra features.
  - `t_ch4`, `t_co` and `t_aai` move by less than 0.01, except `t_aai` with **unmasked** features: −0.016, better in 14 of 15 folds against masked. Cloud-affected SWIR plausibly relates to the aerosol index.
- **Masking makes little overall difference:** unmasked minus masked is −0.003 MCRMSE, better in 11 of 15 folds. Unmasked is better for `t_aai` and `t_firms` and slightly worse for `t_ch4` and `t_co`.

## 1. Inspection before implementation

| Item | Verified value | Source |
|---|---|---|
| File format | `uint16`, HWC `(384, 384, 14)`, 4,439 files (3,218 train + 1,221 test), none missing | `reports/dataset_inspection.md`; checked again during extraction |
| Band order | B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, **B11 (idx 10)**, **B12 (idx 11)**, **SCL (idx 12)**, **CLDPRB (idx 13)** | `data/obscura/README.md`, `obscura.data.BANDS` |
| Reflectance scale | DN × 1e-4 | README |
| Nodata | All 12 reflectance bands = 0 (rare: 3 of 300 sampled chips) | existing `chips.py`, re-checked |
| Clouds and shadow | SCL 3 (shadow), 8/9 (cloud), 10 (cirrus); CLDPRB 0–100 | README, SCL codes |
| SCL 1 (saturated/defective) | **Never present** in a 300-chip sample. It is kept as clear on purpose, because masking it could remove exactly the very bright SWIR pixels of interest. | pixel check |
| B12 saturation | B12 maxima pile up at about **15,300 DN (≈1.53 reflectance)**; 59% of chips reach ≥ 1.4 | pixel check |
| Typical SWIR | Chip B12 median ≈ 0.19, 99th percentile ≈ 0.46; bulk B12/B11 ratio 0.44–1.24 (1st–99th percentile) | pixel check |
| Masking check | Our clear-pixel B11/B12 means match the dataset's `b11_mean`/`b12_mean` at **r = 0.9998** | `reports/cv/E6_feature_extraction_summary.json` |

**Clear mask:** valid pixel, CLDPRB < 40 (the documented `s2_cloud_frac` definition), and SCL not in {0, 3, 8, 9, 10}.

Every threshold was fixed **before** looking at any target:
- **Absolute reflectance:** 0.4, 0.6, 0.8 and 1.2, plus ≥ 1.5 (near the ceiling).
- **Within-chip robust z-scores:** pixels at least 6 or 10 robust standard deviations above the chip median.
- **SWIR-anomaly candidate:** B12 ≥ 0.8 and B12/B11 ≥ 1.2, modelled on the normalised hotspot index idea.
- **Spatial windows:** 8-connected regions; a central window of 50% × 50%.

The pixel check showed that a 0.5 threshold is crossed in 98% of chips (bright desert soils), which is why the thresholds lean on ratios, saturation and within-chip anomalies.

## 2. Features (93 extracted, 52 used in the masked model sets)

| Group | n | Content | Median between-site variance share |
|---|---|---|---|
| **dist** | 21 | B11 and B12 on clear pixels: mean, std, min, max, p90, p95, p99, IQR, skew; B12/B11 ratio p50, p99, max (where B11 ≥ 0.01) | **0.79** (largely a site fingerprint) |
| **bright** | 20 | Fraction of clear pixels above 0.4 / 0.6 / 0.8 / 1.2; robust-z ≥ 6 / 10 counts and fractions (B11, B12); SWIR-anomaly count and fraction; near-saturation count; share of anomaly pixels that are clear | **0.16** (mostly varies by date) |
| **spatial** | 11 | SWIR-anomaly regions (count, largest, mean size); B12 ≥ 1.2 regions (count, largest, mean size); bright-pixel centroid distance from centre, dispersion, central-window share; brightest-1% share of B12 excess; share of bright pixels that are clear | **0.50** |
| unmasked versions | 41 | The dist and bright statistics recomputed on all valid pixels, for the masking comparison | 0.55 |

- **Engineering:** the features were extracted once and cached at `data/processed/chip_features_v1.parquet`, with the config and its hash in `data/processed/chip_features_v1_config.json`. Each row is keyed by `sample_id`, sorted, with no duplicates.
- **Determinism:** a re-extracted subset matched the cache bit for bit.
- **Missing values:** the 3 fully cloudy chips have no masked statistics, and chips with no bright pixels have no centroid, dispersion or share features. Nothing is imputed; XGBoost handles NaN.
- **Train→test shift:** median KS statistic is 0.07–0.09 per group, similar to the base features.
- **Descriptions** of every feature are in `reports/cv/E6_feature_descriptions.csv`.
- **Limitation:** each site's frame was cropped to its facility, so the ground size of a pixel varies between sites. Pixel counts and region sizes are therefore not comparable in metres across sites.

## 3. Experiment design

- Same outer folds (`folds_v1.csv`, hash `23886db1ec86`) and seeds {0, 1, 2} as E1–E5. The inner site-grouped folds are **identical to E4's** (asserted for every feature set).
- XGBoost with E3/E4 settings unchanged. Each target is trained only on its own labelled rows.
- E4's nested per-target shrinkage is applied, with α chosen on inner site-grouped OOF predictions only.
- Each set = the 29 base features + one chip group. `site_key`, `sample_id` and the targets are rejected by guards.
- The E4 reference is read from its saved outputs, so its numbers are exactly those already reported.

## 4. Results

### Pooled OOF RMSE after nested shrinkage (mean of 3 seeds)

| Feature set | t_ch4 | t_no2 | t_co | t_aai | t_firms | **MCRMSE** | ± seeds |
|---|---|---|---|---|---|---|---|
| E4 reference (29 base) | 1.0103 | **0.9300** | 0.9960 | 0.6286 | 1.0125 | 0.9155 | 0.002 |
| + B11/B12 distribution (50) | **1.0028** | 0.9453 | 0.9972 | 0.6244 | 0.9812 | 0.9102 | 0.003 |
| + bright-pixel (49) | 1.0103 | 0.9431 | 0.9945 | 0.6237 | 0.9112 | 0.8966 | 0.001 |
| + spatial (40) | 1.0118 | **0.9270** | **0.9912** | 0.6262 | 0.9167 | 0.8946 | 0.004 |
| + combined (81) | 1.0055 | 0.9488 | 0.9943 | 0.6227 | 0.8642 | 0.8871 | 0.004 |
| + combined, unmasked (80) | 1.0085 | 0.9445 | 0.9971 | **0.6126** | **0.8583** | **0.8842** | 0.003 |

### Fold-paired change vs E4 (15 outer folds; mean Δ, folds better)

| Feature set | t_ch4 | t_no2 | t_co | t_aai | t_firms | **MCRMSE** |
|---|---|---|---|---|---|---|
| + distribution | −0.008 (14) | +0.016 (3) | +0.001 (6) | −0.005 (8) | −0.033 (12) | −0.006 (12) |
| + bright-pixel | −0.000 (8) | +0.014 (2) | −0.002 (8) | −0.005 (9) | **−0.095 (14)** | −0.018 (14) |
| + spatial | +0.001 (7) | −0.003 (9) | −0.005 (12) | −0.002 (10) | **−0.088 (13)** | −0.020 (13) |
| + combined | −0.005 (11) | +0.019 (1) | −0.002 (8) | −0.006 (9) | **−0.139 (14)** | **−0.027 (14)** |
| + combined, unmasked | −0.002 (8) | +0.016 (5) | +0.000 (8) | −0.016 (11) | **−0.146 (14)** | **−0.030 (15)** |

![Per-target change vs E4](figures/e6_delta_vs_e4_by_target.png)

![Outer-fold MCRMSE change](figures/e6_outer_fold_mcrmse_delta.png)

### Shrinkage now trusts the `t_firms` model

The median inner-selected α for `t_firms` rises from **0.15** in E4 to **0.55** with distribution features, 0.80 with bright-pixel, 0.85 with spatial, and **1.00** with the combined sets. Inner CV, which never sees outer labels, independently judged that the chip-feature models carry transferable `t_firms` signal. For the other targets, α is essentially unchanged.

### Feature importance

With the combined set, chip features account for **79%** of the `t_firms` model's gain. For the other targets the share is 39–62%, which mostly *replaces* correlated base features rather than adding accuracy.

| Target | Top chip features (combined set, gain share) |
|---|---|
| t_firms | `spat_hot_largest_px` 0.139, `dist_ratio_clr_max` 0.112, `spat_b12bright_nregions` 0.110 |
| t_aai | `dist_b12_clr_mean` 0.148 (≈ the existing `b12_mean`), `dist_b12_clr_p90`, `dist_b11_clr_min` |
| t_no2 | `dist_b12_clr_std`, `bright_b11_ge0.4_frac_clr`, `dist_ratio_clr_max` |
| t_ch4 / t_co | B11 IQR, B12 skew, B12/B11 ratio max/p99 (each ≤ 0.04) |

In the bright-pixel set alone, `bright_b12_nearsat_count_all`, the number of near-saturated B12 pixels, is the top `t_firms` feature (0.198).

![Chip importance share](figures/e6_chip_importance_share.png)

## 5. Does the improvement generalise to unseen sites?

Every number above already comes from **site-grouped** CV: each site is evaluated only by models that never saw it. The checks below ask what kind of generalisation that is.

**OOF correlation, E4 vs combined (mean of seeds):**

| Target | E4 overall / between-site / within-site | Combined overall / between-site / within-site |
|---|---|---|
| t_firms | −0.05 / −0.04 / 0.04 | **0.51 / 0.73 / 0.15** |
| t_aai | 0.78 / 0.85 / 0.56 | 0.78 / 0.85 / 0.58 |
| t_no2 | 0.37 / 0.34 / 0.35 | 0.32 / 0.25 / 0.32 |
| t_ch4 | −0.06 / −0.04 / 0.01 | −0.01 / 0.07 / 0.05 |
| t_co | 0.11 / 0.09 / 0.06 | 0.11 / 0.13 / 0.06 |

**`t_firms` RMSE by how often a site is active** (combined vs E4; each site unseen when evaluated):

| Site activity (fraction of dates above floor) | Sites | E4 | Combined |
|---|---|---|---|
| Never active | 31 | 0.460 | **0.389** |
| ≤ 20% | 35 | 0.682 | **0.634** |
| 20–70% | 7 | **1.305** | 1.340 |
| > 70% | 8 | 2.260 | **1.745** |

**Concentration check:**

| Sites excluded (largest gains first) | E4 | Combined | Δ |
|---|---|---|---|
| None | 1.0125 | 0.8642 | −0.148 |
| Top 3 | 0.8249 | 0.7604 | −0.064 |
| Top 5 | 0.7627 | 0.7273 | −0.035 |
| Top 10 | 0.7084 | 0.7026 | −0.006 |

![Per-site change](figures/e6_per_site_delta.png)

**What this means:**
- **The gain is real cross-site generalisation, not memorising sites.** Models trained without a site still recognise, from its chips, whether it looks like a facility with persistent SWIR anomalies. They predict higher values there and lower values at quiet-looking sites. Both ends improve: 31 never-active sites and 8 highly active sites.
- **It is mostly about the type of facility, not timing.** Within-site correlation is only 0.15. The SWIR features barely track *which dates* a site is active; `dist_ratio_clr_max` has a within-site Spearman of 0.00.
- **It rests on a small number of strongly active facilities.** About 65% of the reduction in squared error comes from 3 persistently active training sites, and only 8 sites are active more than 70% of the time. Whether test facilities include such sites is unknown, so the expected leaderboard gain is uncertain. It could be smaller, or larger.
- **The intermediate-activity sites (20–70%) do not improve.** Those are the cases where predicting which dates are active would matter most.
- **Possible confounders remain.** The features respond to bright SWIR structures generally. Persistent anomalies could reflect flares, or facility structures (metal roofs, tanks, hot industrial surfaces) that merely go with flaring facilities. These data can't tell those apart.

## 6. Masking

| | MCRMSE | t_aai | t_firms |
|---|---|---|---|
| Combined, masked | 0.8871 | 0.6227 | 0.8642 |
| Combined, unmasked | 0.8842 | **0.6126** | 0.8583 |
| Unmasked − masked (folds better) | −0.003 (11/15) | **−0.010 (14/15)** | −0.007 (12/15) |

- **Masking barely matters for `t_firms`.** Pooled over all chips, 70% of SWIR-anomaly candidate pixels lie in clear regions, and for the median chip all of them do (`bright_hot_clear_share`).
- **For `t_aai`, unmasked statistics help consistently.** Clouds and haze in the chip plausibly relate to the absorbing aerosol index, so masking discards relevant information.
- **On the distribution statistics themselves,** masking changes the maximum and skew most and the mean and percentiles least (see the quality report).

## 7. Conclusions

1. **SWIR chip statistics give the first substantial `t_firms` improvement** (1.0125 → 0.864, 14 of 15 folds) and lower overall MCRMSE from 0.9155 to about 0.885 (14–15 of 15 folds), validated across unseen sites with nested shrinkage.
2. **The signal is mainly about facility type.** It is driven by a few persistently anomalous sites and doesn't predict dates within a site.
3. **Chip features hurt `t_no2`** (+0.015 to +0.019 in most sets) and do little for `t_ch4` and `t_co`. A single shared feature set is therefore not ideal. The obvious next step is **per-target feature sets**: chip features for `t_firms` (and possibly unmasked ones for `t_aai`), base features for `t_no2`. That choice must be made by **inner** CV, not by reading these outer-fold tables, to keep the score honest.
4. **The hurdle model from E5 deserves a retry** now that stage 1 has a feature with transferable signal.

## 8. Correctness and reproducibility

| Check | Result |
|---|---|
| Same outer folds and seeds as E1–E5 | Hash `23886db1ec86`; inner folds identical to E4 for every set |
| No forbidden features | Guards in `check_features`; tested |
| Thresholds and α not tuned on outer labels | Thresholds fixed in `EXTRACTION_CONFIG` before modelling; α chosen in inner CV |
| E1–E5 outputs untouched | SHA-256 of all **94** earlier output files identical before and after (`reports/cv/E6_run_check_cv1.json`) |
| Feature determinism | Re-extracted subset bit-identical to the cache; a test re-extracts a real chip and compares |
| Experiment determinism | Two full runs gave byte-identical files for all **59** E6 outputs |
| Masking check | Clear-pixel means vs the dataset's `b11_mean`/`b12_mean`: r = 0.9998 |
| Tests | **65 pass** (13 new in `tests/test_chip_features.py`) |

The new tests cover:
- **Masking:** mask definitions, including keeping SCL 1; masked statistics ignore cloud pixels while unmasked ones see them; fully cloudy chips give NaN masked features without errors.
- **Feature values:** anomaly counts, region counts and sizes, central share, statistics matching numpy, the ratio-validity rule.
- **Validity:** rejection of duplicate IDs, infinite values and out-of-range fractions.
- **Sample alignment:** deterministic, sorted output regardless of input order, with each row matching its own image.
- **Missing or bad images:** missing images, duplicate IDs and wrong shapes raise errors.
- **Cache:** reuse when the config matches, re-extraction when it doesn't.
- **Feature groups and coverage:** groups exclude forbidden and unmasked columns, the real cache covers every train/test ID, and it matches a fresh extraction.

## Artifacts

| File | Contents |
|---|---|
| `data/processed/chip_features_v1.parquet` | Cached chip feature table (4,439 × 93, keyed by `sample_id`) |
| `data/processed/chip_features_v1_config.json` | Extraction config and hash |
| `reports/e6_chip_feature_quality.md` | Integrity, masking check, per-feature missingness, between-site share, train/test KS, masked vs unmasked |
| `reports/cv/E6_feature_descriptions.csv`, `E6_feature_extraction_summary.json` | Feature dictionary and extraction summary |
| `outputs/oof/E6{a..e}_*_{raw,shrunk}_cv1_oof.parquet` | OOF predictions, raw and shrunk |
| `reports/cv/E6{a..e}_*_{raw,shrunk}_cv1_{fold_metrics,pooled_metrics,summary}.csv` | Per-target and pooled metrics |
| `reports/cv/E6{a..e}_*_alphas_cv1.csv`, `*_importance_cv1.csv` | Inner-selected α; per-fold gain importance |
| `reports/cv/E6_{pooled,delta_vs_E4,fold_mean_delta,folds_better,alpha_median,chip_importance_share,within_between_corr,per_site_summary}_cv1.csv` | Comparison tables |
| `reports/cv/E6_per_site_delta_E6d_combined_vs_E4_cv1.csv`, `E6_robustness_cv1.json`, `E6_robustness_sites_cv1.csv` | Site-level and robustness diagnostics |
| `reports/figures/e6_*.png` | Plots above |

Code: `src/obscura/chip_features.py`, `scripts/extract_chip_features.py`, `scripts/run_e6_chip_features.py`, `scripts/e6_robustness.py`. `shrinkage.nested_shrinkage_cv` now also returns the outer-refit feature importance; this is additive, and E4's outputs were verified unchanged.
