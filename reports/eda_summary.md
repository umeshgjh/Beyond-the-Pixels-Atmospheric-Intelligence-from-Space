# OBSCURA — EDA summary

*2026-11-27 · Source: `notebooks/01_eda.py` / `01_eda.ipynb` (identical cells) · Run: `uv run python notebooks/01_eda.py`*
*Figures: `reports/figures/` · Cached per-chip stats: `data/processed/chip_stats.parquet`, `chip_thumbs16.npy`*
*No models trained. Original data untouched.*

## Headline findings

1. **Images are site fingerprints.**
   - For 92.7% of train chips, the nearest neighbour (by luminance thumbnail) is another chip *from the same site*. Same-site similarity has a median cosine of 0.97; other-site similarity has a median of 0.49.
   - Test chips are no closer to train than train sites are to each other (test→train median 0.50, max 0.82). There are **no near-duplicates across splits**, which confirms that test facilities are unseen.
   - Test chips *are* near-identical to other test chips (median 0.96), so test also has many dates per facility (fig 09).
2. **Several features are site constants.**
   - `elevation` and `slope` are **100% constant within a site**: 29 unique (elevation, slope) combinations across 81 sites.
   - The chip-mean spectral indices are 73–89% between-site (`b12_mean` 0.89, `b11_mean` 0.87, `swir_ratio` 0.82, `ndvi` 0.79).
   - Tree models can use these to *memorise sites*. That looks great under random K-fold and fails on new facilities (fig 07).
3. **Targets are strongly site-driven too.** Site means explain `t_firms` 0.64, `t_aai` 0.57, `t_no2` 0.46, `t_co` 0.34 and `t_ch4` 0.32 of the variance (fig 07, 08). Most learnable signal is "what kind of facility or landscape is this", and that has to generalise across sites.
4. **Row-level feature→target signal is weak, except for `t_aai`.** Strongest |Spearman ρ| per target (fig 06):

   | Target | Strongest feature | \|ρ\| |
   |---|---|---|
   | `t_aai` | `b12_mean` | 0.63 |
   | `t_no2` | `wind_speed` | 0.32 |
   | `t_firms` | `slope` | 0.22 |
   | `t_co` | `awei` | 0.18 |
   | `t_ch4` | `slope` | 0.17 |

   `t_aai` tracks bare versus vegetated surfaces: SCL bare share ρ = +0.60, vegetation share ρ = −0.58. That is plausibly desert dust and surface-albedo signal. NO₂ falling with wind speed is physically sensible, because wind disperses the plume.

## Targets (figs 01–03)

- All targets have train mean ≈ 0 and SD ≈ 1, as documented.
- `t_no2` (skew 3.0) and `t_co` (1.7) are right-skewed with long tails. Those tail rows will dominate RMSE.
- `t_firms` is **zero-inflated**: 83% of rows sit at the floor (−0.439), and 31 of 81 sites never leave it.
- Cross-target correlation is weak. The largest is `t_no2`–`t_co` (Spearman ≈ 0.35). Multi-output models will gain little from sharing; per-target models are a reasonable default.
- **Missing labels:**
  - `t_ch4` is missing 65.4% overall, ranging from 17% to 100% per site. 5 sites have no `t_ch4` at all, and every site is missing at least some.
  - Missingness rises with cloud: from 48% in the clearest quartile to 79% in the cloudiest. It also rises with humidity and precipitation (ρ ≈ 0.23–0.28), and with month (up to 90% in one month bin).
  - So labelled `t_ch4` rows are skewed toward dry, clear conditions. The metric scores only labelled test rows, which should share that bias, so this is acceptable.
  - `t_no2` is missing 2.7% and `t_co` 0.9%.

## Features (figs 04–06)

- **Train→test shift**, measured by Kolmogorov–Smirnov (KS) statistic: `elevation` 0.34, `bsi` 0.19, `ndii` 0.19, `nbri` 0.17, `slope` 0.16, `humidity` 0.13. Test facilities are higher, steeper, barer and drier. Only 29% of test rows have elevation 0, versus 56% of train.
- **No obvious placeholder values** in the weather columns. The only dominant values are physical: `precipitation` = 0 (82%), `elevation` = 0 (coastal), `slope` = 1. The README's "weather can be missing near coasts" does not show up as NaNs or spikes, so it may have been filled upstream; we can't tell.
- **Redundant features:** 8 pairs have |ρ| ≥ 0.95, e.g. `nbr2`/`swir_ratio` 0.99, `b11_mean`/`b12_mean` 0.98, `ndvi`/`ndre` 0.98. That's harmless for trees but matters for feature-importance interpretation.
- `month_sin` / `month_cos` take 12 discrete positions and are almost entirely within-site variation (between-site share ≈ 0.02–0.05). Month is a genuinely transferable feature.

## Leakage checks

| Check | Result |
|---|---|
| Train/test ID overlap | none |
| Row order (train) | shuffled: 3,166 site runs across 81 sites; lag-1 autocorrelation ≈ 0 |
| Row order (test) | shuffled: lag-1 autocorrelation of static features ≈ 0, so no ordering leak |
| `sample_id` vs targets | no relation (\|ρ\| < 0.04) |
| Exact or near-duplicate chips train↔test | none (max cosine 0.82) |
| Static features shared train↔test | 11 of 33 test (elevation, slope) combinations also occur in train. This is coincidental quantization, not shared sites |
| CSV vs chip consistency | `s2_cloud_frac` vs chip CLDPRB ≥ 40: r = 0.991; `b11_mean` vs cloud-masked chip B11: r = 0.9999 |

**Main leakage risk is in validation, not the data.**
- Any split that puts one site in both train and validation will massively overstate performance, because chips and static features identify the site.
- **GroupKFold on `site_key` is mandatory**, and so is any target encoding or fitted preprocessing done inside folds.
- Test sites can be recognised *within* test from image similarity. Grouping test rows that way, e.g. for per-site smoothing of predictions, is a grey area under the "do not try to identify sites" rule, so it is **not** planned without explicit confirmation.

## Images (figs 10–12)

- Chips show clearly centred industrial facilities (tank farms, refineries, mines). Framing is stable across dates within a site.
- **Clouds:**
  - Median cloud fraction (CLDPRB ≥ 40) is 1.6% in train and 0.7% in test, with a maximum of about 33%. After masking, the median clear fraction is 0.97.
  - **CLDPRB can under-flag clouds.** One example chip (fig 10, site 2) is visibly heavily clouded but has cloud40 = 0.03. Image models need to be robust to this, or should use SCL as well.
- **SCL composition:** bare 67% (train) vs 73% (test), vegetation 13% vs 11%, water 9.3% vs 7.3%. This matches the tabular shift toward barer test sites. The "snow" class at 1.8% is probably mostly bright roofs and tanks misclassified.
- **Pixel quality:** about 21% of train chips (15% of test) have more than 1% of pixels zero in at least one band. Only 0.4% have more than 1% of pixels with *all* bands zero (true nodata).
- **Band distributions** (per-chip means) shift moderately train→test, consistent with the land-cover difference (fig 11).
- **Image-statistic signal:** per-band texture (std) is weakly related to `t_ch4` (ρ ≈ 0.12–0.14). The SCL water share relates to `t_ch4` (ρ 0.22) and the bare and vegetation shares to `t_aai`. Image features may add some signal, but the bar is low: much of it overlaps the existing spectral indices.

## Implications for modelling

1. **Validation:** repeated GroupKFold over the 81 sites (e.g. 5 folds × 3 seeds), with folds saved once and reused by every model. Score with the masked mean column-wise RMSE. Report per-target RMSE and the train-mean baseline, which will score above 1.0 under grouped CV.
2. **Feature risk:** compare models with and without site-constant features (`elevation`, `slope`, chip-mean indices), since they may help or may just enable memorisation. Expect heavy regularisation (shallow trees, large min-child counts) to help.
3. **Per-target handling:**
   - `t_ch4`: train on labelled rows only (1,113 rows, 76 sites), the noisiest target.
   - `t_firms`: try a plain regressor against a hurdle model (P(detect) × E[value | detect]).
   - `t_no2`, `t_co`: compare plain RMSE regression against robust losses, evaluating on RMSE.
4. **Shrinkage toward the mean:** with weak row-level signal and big between-site variance, partially shrinking predictions toward 0 (the train mean) may lower RMSE on unseen sites. Tune this in grouped CV.
5. **Vision:** chips identify sites very well, so image models will overfit sites unless CV is grouped. Pretrained frozen embeddings plus a regularised head are the sensible first step, not fine-tuning. Pursue only if they beat the tabular baseline under grouped CV.

## Environment blocker (before modelling)

`lightgbm` and `xgboost` are installed but **cannot load**: macOS lacks the OpenMP runtime (`libomp.dylib`), and Homebrew is not installed. This needs to be resolved before step 3 (see the main conversation for options). `kaggle` also fails to import (missing `six`); that's not needed until submission upload.
