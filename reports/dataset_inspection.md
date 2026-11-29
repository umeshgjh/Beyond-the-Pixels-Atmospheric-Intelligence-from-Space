# OBSCURA dataset inspection

*Generated 2026-11-27. Read-only inspection of `data/obscura/` (dataset pipeline v3.0.0).*
*Reproduce with:* `uv run --no-project --python 3.11 --with pandas --with numpy --with tifffile --with imagecodecs python -I scripts/inspect_dataset.py data/obscura 80`

## 1. Files

| Path | Type | Size | Notes |
|---|---|---|---|
| `README.md` | official docs | 4.6 KB | Column dictionary, metric, split rules (summarised below) |
| `train.csv` | CSV | 814 KB | 3,218 rows × 36 cols |
| `test.csv` | CSV | 260 KB | 1,221 rows × 30 cols |
| `sample_submission.csv` | CSV | 44 KB | 1,221 rows × 6 cols, all zeros |
| `images/*.tif` | GeoTIFF-less TIFF | 8.6 GB total | 4,439 files, 0.9–3.0 MB each (median 2.1 MB) |

**Total: 8.6 GB.** No archives, no other metadata files, no subdirectories besides `images/`.

## 2. Official documentation (key points from `README.md`)

- **Task:** for each anonymised site-window, jointly predict 5 targets from a Sentinel-2 chip plus weather, terrain and surface features.
- **Targets** are Sentinel-5P quantities over a 10 km window. Gas targets are enhancements (window mean minus the 30–75 km background-ring median). All are **z-scored with unpublished train statistics**.
- **Metric:** masked mean column-wise RMSE. For each target, RMSE over the test rows where it was measured, then averaged over the 5 targets. Lower is better. Predicting the train mean scores about 1.0 in-distribution and **worse on held-out facilities**.
- **Splits:** train, public test and private test have **disjoint facilities and disjoint, non-overlapping time periods**; the private test is the latest. `site_key` is given for GroupKFold.
- **Rules:** do not try to identify sites, locations or dates, and do not use outside satellite, weather or methane data. Violations invalidate submissions.

## 3. Tabular schema

- **ID:** `sample_id` (16-char hex, unique, no train/test overlap, matches `images/<sample_id>.tif`).
- **Group:** `site_key` (train only, 12-char hex). **81 sites**, 4–72 rows per site (median 39); 2 sites have <10 rows.
- **Targets (train only):** `t_ch4, t_no2, t_co, t_aai, t_firms`.
- **Features (29, identical names and order in train/test, all float64):**
  `month_sin, month_cos, temperature, humidity, wind_speed, wind_direction, precipitation, solar_rad, elevation, slope, s2_cloud_frac, ndvi, evi, savi, ndre, ndwi, mndwi, awei, nmdi, nbri, nbr2, bsi, bi, swir_ratio, ndii, hsfi, ohi, b11_mean, b12_mean`
- **Submission:** `sample_id` + 5 targets; IDs match `test.csv` in set and order.

### Missing values

| Column(s) | Train | Test |
|---|---|---|
| `t_ch4` | 2,105 (65.4%) | — |
| `t_no2` | 88 (2.7%) | — |
| `t_co` | 30 (0.9%) | — |
| `t_aai`, `t_firms` | 0 | — |
| 18 spectral indices + `b11_mean`, `b12_mean` | 2 rows | 1 row |
| Weather, terrain, month, `s2_cloud_frac` | 0 | 0 |

The rows with missing indices have chips whose SCL is entirely cloud, shadow or cirrus classes (3, 8, 9, 10), so the cloud-masked mean is undefined.

## 4. Targets

| Target | n observed | Median | Min | Max | Skew | Between-site R² |
|---|---|---|---|---|---|---|
| `t_ch4` | 1,113 | -0.005 | -4.58 | 3.49 | -0.17 | 0.32 |
| `t_no2` | 3,130 | -0.352 | -2.79 | 7.64 | 3.04 | 0.46 |
| `t_co` | 3,188 | -0.108 | -6.69 | 9.08 | 1.70 | 0.34 |
| `t_aai` | 3,218 | -0.176 | -2.96 | 4.18 | 0.72 | 0.57 |
| `t_firms` | 3,218 | -0.439 | -0.44 | 3.37 | 1.98 | 0.64 |

- Train means are 0 and SDs are 1, consistent with the documented z-scoring.
- **`t_firms` is zero-inflated:** 82.6% of rows sit at the floor value -0.439 ("no detection"). 31 of 81 sites are *always* at the floor.
- **`t_ch4`** is missing for 65% of rows and *entirely* missing for 5 sites. Its missingness correlates only weakly with `s2_cloud_frac` (r = 0.18).
- Target correlations are weak. The largest are `t_no2`–`t_co` at 0.35 and `t_ch4`–`t_firms` at -0.23.
- **Site identity explains 32–64% of target variance** (between-site R² above). Test sites are unseen, so this is the main generalisation risk.
- Rows by number of observed targets: 5 → 1,094; 4 → 2,033; 3 → 83; 2 → 8. No row is missing all targets.

## 5. Features

- No constant columns. No duplicate feature rows within or across splits.
- Values are quantized as documented (e.g. elevation in 50 m steps).
- `elevation == 0` for **56% of train vs 29% of test** rows.
- Month coverage is roughly uniform over all 12 months in both splits. Only month is available; there is no year or day.
- **Train→test shift** (standardized mean difference): `elevation` +0.73, `slope` +0.36, `bsi` +0.31, `humidity` -0.30, `nbri`/`ndii` -0.22. The test facilities look more inland, higher, drier and barer.

## 6. Images

- **4,439 TIFFs = 3,218 train + 1,221 test.** Every CSV row has an image; there are no orphan images.
- **All files:** shape `(384, 384, 14)` (HWC, pixel-interleaved), `uint16`, single page, Deflate compression (code 8) with predictor. **No GeoTIFF tags**, matching the docs.
- **Band order (docs):** B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B11, B12, SCL, CLDPRB.
- **Pixel sample (80 chips):**
  - Reflectance bands range 0 to ~18,300 DN (×1e-4 gives reflectance).
  - SCL takes values 0–11; the shares are 5 (bare) 73%, 4 (vegetation) 9.5%, 6 (water) 8.8%, 10 (cirrus) 3.6%.
  - CLDPRB ranges 0–100.
- **Consistency checks:**
  - `s2_cloud_frac` vs the chip's share of CLDPRB ≥ 40: r = 0.985.
  - `b11_mean` vs the chip's B11 mean after masking out SCL clouds (CLDPRB < 40): r = 1.000, ratio 1.000.
  - So the CSV indices are derived from these chips.
- About 11% of sampled chips have more than 1% zero-valued pixels in some reflectance band, likely nodata at swath or frame edges.
- Pixel extent per chip is not constant across sites ("frame curated to facility"), so the ground resolution of a pixel varies between sites.

## 7. Potential issues and implications

1. **Domain shift is the core challenge.** Test facilities and time periods are unseen; site explains up to 64% of target variance; elevation and land cover shift noticeably. **GroupKFold on `site_key` is mandatory.** Random K-fold will be heavily optimistic.
2. **The time shift can't be validated directly.** There's no year or date, so a temporal holdout is impossible and CV will not capture time drift. Expect CV-to-leaderboard gaps.
3. **Masked loss and metric.** Training and CV scoring must ignore missing targets per column. `t_ch4` has only 1,113 labelled rows from 76 sites, so it's the noisiest target to validate.
4. **`t_firms` is zero-inflated.** Consider a hurdle model (P(detect) × E[value | detect]) or simply a regressor; evaluate by RMSE.
5. **Skewed targets** (`t_no2`, `t_co`). RMSE is sensitive to the tails, so check robustness to outliers in CV.
6. **Small number of groups (81).** Fold scores will have high variance. Use repeated GroupKFold with several seeds and report mean ± SD.
7. **Undocumented imputation?** The README says weather "can be missing near coasts", yet no weather values are missing. The data may already be filled, possibly with a sentinel. Check for spikes or suspicious modes in the weather columns during EDA.
8. **Images.** At 8.6 GB, the chips should be pre-processed once into cached arrays or embeddings. Clouds aren't masked, so use SCL/CLDPRB. There's no georeferencing and scale varies. Pretrained RGB backbones will see only 3 of the 12 spectral bands unless we use a multispectral model.
9. **Rules constraint.** We must not reconstruct locations or dates. Clustering test chips into pseudo-sites (e.g. for test-time grouping) is a grey area and should be avoided unless the rules clearly allow it.
10. **Minor:** 3 rows have NaN spectral indices (all-cloud chips). LightGBM and XGBoost handle NaN natively.
