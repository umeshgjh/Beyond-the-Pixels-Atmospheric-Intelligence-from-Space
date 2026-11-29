# OBSCURA E7: target-specific feature-set selection (nested)

*2026-11-27 · Run: `uv run python scripts/run_e7_target_selection.py` (~13 min) · Full tables: [`reports/cv/E7_tables.md`](cv/E7_tables.md) · Earlier: [E4](model_comparison_e4.md), [E6](model_comparison_e6.md)*
*Tabular only (XGBoost + E4 nested shrinkage) on the cached SWIR chip features. No deep learning, no test labels, no use of outer folds to pick a winner.*

## TL;DR

- **Score:** per-target feature-set selection inside the outer training partition scores **0.8834** pooled OOF MCRMSE.

  | Comparison | MCRMSE | E7 − other | E7 better / worse (15 folds) |
  |---|---|---|---|
  | E4 (29 base) | 0.9155 | −0.031 | **15 / 0** |
  | E6 combined masked | 0.8871 | −0.004 | 11 / 4 |
  | E6 combined unmasked | 0.8842 | −0.001 | 9 / 6 (a tie) |

  The selection rule was fixed before seeing outer results (lowest inner OOF RMSE after shrinkage), so 0.8834 is a valid estimate. **It is not reliably better than simply using the unmasked combined set for every target.**
- **Selection is decisive only where the signal is large:**
  - **`t_firms`:** a chip set is chosen in 15 of 15 folds (F5 in 10, F4 in 4). Its inner advantage over the base features is 0.13 RMSE.
  - **`t_aai`:** F5 in 11 of 15 folds; inner advantage 0.02.
  - **`t_co`:** F3 in 13 of 15 folds, but the inner margin is only 0.003.
  - **`t_ch4` and `t_no2`:** unstable, with 4 different sets each. Inner differences of 0.001–0.004 are smaller than the noise between candidates.
- **`t_no2` is the cautionary case.** Selection didn't recover E4's `t_no2` score: 0.939 against 0.930, with E7 worse in 7 of 15 folds. When candidates differ by less than the inner noise, the minimum-RMSE choice is close to random and pays a small selection cost. It is still better than forcing the combined set on `t_no2` (0.945–0.949).
- **The gains hold up under unseen-site validation, but they rest on `t_firms`,** the same concentration seen in E6:
  - Removing the 3 sites with the largest `t_firms` gains cuts the improvement over E4 from −0.032 to −0.014; removing the top 10 leaves −0.002.
  - Every number comes from site-grouped outer folds with site-grouped inner selection.
- **Cost:** 2,700 XGBoost fits and 763 s per run (870 s when sharing the CPU with the test suite), about **7.6× E4** (450 fits, ~100 s) and about **5.5× a single E6 run**, for a gain over E6-unmasked that is within noise.

## 1. Method

**Candidates** (cached chip features, `chip_features_v1.parquet`, config `4e2e26cf8801`; no re-extraction, checked by the cache file's timestamp):

| Set | Features | n |
|---|---|---|
| F0 | 29 base numerical features (= E4) | 29 |
| F1 | + B11/B12 distribution statistics (masked) | 50 |
| F2 | + bright-pixel statistics (masked) | 49 |
| F3 | + spatial concentration statistics | 40 |
| F4 | + combined masked SWIR | 81 |
| F5 | + combined unmasked SWIR | 80 |

**Nested procedure** (`src/obscura/selection.py`), for each of 3 seeds × 5 outer folds:
1. Take **only the outer training partition**.
2. For every candidate, run the E4 procedure (`fit_nested_shrinkage`):
   - 5 site-grouped inner folds, the same for all candidates and identical to E4's;
   - inner OOF predictions;
   - per-target α on the 0–1 grid in steps of 0.05;
   - a refit on the full outer training partition.
3. **Separately for each target:** pick the candidate whose *shrunk* inner OOF prediction has the lowest masked RMSE, only over rows where that target is labelled. Ties go to the simpler set (lower index).
4. Predict the outer validation partition with that candidate's refit model, shrunk with that candidate's α toward the training-partition mean.

Outer validation rows only ever reach `predict()`. `site_key`, `sample_id` and the targets are blocked from the feature lists.

## 2. Results

### Pooled OOF RMSE (mean of 3 seeds)

| Model | t_ch4 | t_no2 | t_co | t_aai | t_firms | **MCRMSE** | ± seeds |
|---|---|---|---|---|---|---|---|
| E4 (29 base) | 1.0103 | **0.9300** | 0.9960 | 0.6286 | 1.0125 | 0.9155 | 0.002 |
| E6 combined masked | 1.0055 | 0.9488 | 0.9943 | 0.6227 | 0.8642 | 0.8871 | 0.004 |
| E6 combined unmasked | 1.0085 | 0.9445 | 0.9971 | **0.6126** | **0.8583** | 0.8842 | 0.003 |
| **E7 per-target selected** | **1.0044** | 0.9390 | **0.9914** | 0.6193 | 0.8627 | **0.8834** | 0.005 |

Per-seed MCRMSE for E7 is 0.876 / 0.888 / 0.886, against 0.881 / 0.889 / 0.883 for E6 unmasked. E7 is lower on two seeds and higher on one.

![Per-target RMSE](figures/e7_per_target_rmse.png)

### Fold-paired comparison (15 outer folds; mean Δ, better / worse)

| | t_ch4 | t_no2 | t_co | t_aai | t_firms | **MCRMSE** |
|---|---|---|---|---|---|---|
| E7 vs E4 | −0.006 (10/1) | +0.009 (3/7) | −0.005 (11/2) | −0.010 (10/4) | **−0.142 (14/1)** | **−0.031 (15/0)** |
| E7 vs E6 masked | −0.001 (7/6) | −0.011 (10/5) | −0.002 (10/5) | −0.004 (10/4) | −0.002 (8/3) | −0.004 (11/4) |
| E7 vs E6 unmasked | −0.005 (12/2) | −0.007 (7/6) | −0.005 (11/4) | +0.007 (0/4) | +0.005 (1/4) | −0.001 (9/6) |

Counts don't always add up to 15, because some folds tie exactly when E7 picked the same set as the comparator.

**Improvements and regressions:**
- **Against E4:** no fold regresses on MCRMSE.
- **Against E6 unmasked:** E7 helps `t_ch4` and `t_co`, where it often avoids the combined set. It loses a little on `t_aai` and `t_firms` in the folds where it *didn't* pick F5. Overall it's a wash.

![Fold deltas](figures/e7_fold_mcrmse_delta.png)

## 3. Selection behaviour

### Frequencies (15 outer folds per target)

| Target | F0 | F1 | F2 | F3 | F4 | F5 | Modal (share) | Distinct sets | Entropy (bits) | Median inner advantage over F0 | Median margin, best vs runner-up |
|---|---|---|---|---|---|---|---|---|---|---|---|
| t_ch4 | 4 | **9** | 0 | 1 | 1 | 0 | F1 (60%) | 4 | 1.47 | 0.004 | 0.001 |
| t_no2 | 5 | 0 | 2 | **6** | 0 | 2 | F3 (40%) | 4 | 1.83 | 0.002 | 0.004 |
| t_co | 2 | 0 | 0 | **13** | 0 | 0 | F3 (87%) | 2 | 0.57 | 0.003 | 0.003 |
| t_aai | 1 | 1 | 1 | 0 | 1 | **11** | F5 (73%) | 5 | 1.37 | 0.022 | 0.007 |
| t_firms | 0 | 0 | 0 | 1 | 4 | **10** | F5 (67%) | 3 | 1.16 | **0.132** | 0.011 |

![Selection grid](figures/e7_selection_grid.png)

![Selection frequency](figures/e7_selection_frequency.png)

### Stability

- **Stable:** `t_firms` always gets a chip set: F4 and F5 together in 14 of 15 folds, with the same modal set on every seed. `t_aai` gets F5 in 11 of 15, modal on every seed. `t_co` gets F3 in 13 of 15.
- **Unstable:** for `t_ch4`, F1 is chosen 9 times but F0 on seed 2. For `t_no2`, 4 sets each win 2–6 times, and the modal set differs between seeds.
- **Stability tracks the size of the effect.** Where the best set beats the base features in inner CV by much more than the margin between candidates (`t_firms`, `t_aai`), the choice is consistent. Where the advantage is about 0.002–0.004, the choice is noise, and per-target selection can't add value there.
- **The selections make physical sense:**
  - **`t_firms`:** SWIR anomaly and saturation features (unmasked or combined).
  - **`t_aai`:** unmasked SWIR, where clouds and haze are informative.
  - **`t_co`:** spatial concentration features. The gain is small but chosen consistently.

### Feature importance in the selected models (mean gain share over 15 models per target)

| Target | Base | Distribution | Bright | Spatial | Unmasked | Top features |
|---|---|---|---|---|---|---|
| t_ch4 | 0.64 | 0.33 | 0.01 | 0.02 | 0.00 | slope, ohi, awei, bi, `dist_b11_clr_iqr` |
| t_no2 | 0.83 | 0.00 | 0.04 | 0.07 | 0.06 | **wind_speed** 0.136, elevation, savi, slope, temperature |
| t_co | 0.87 | 0.00 | 0.00 | 0.13 | 0.00 | slope, elevation, wind_speed, b11_mean, awei |
| t_aai | 0.58 | 0.05 | 0.01 | 0.02 | 0.34 | **`dist_b12_all_mean`** 0.196, b12_mean, bi, solar_rad |
| t_firms | 0.23 | 0.05 | 0.03 | 0.35 | 0.34 | **`spat_hot_largest_px`** 0.110, `dist_ratio_all_max` 0.100, `spat_b12bright_nregions`, `bright_b12_ge1.2_frac_all` |

`t_firms` relies mostly on chip features (77% of gain). `t_no2` and `t_co` remain mostly base-feature models.

## 4. Do the improvements survive unseen-site validation?

All outer scores come from site-grouped folds; every inner split is site-grouped too, as tested and asserted. The extra checks:

**OOF correlation (overall / between site means / within site), E4 → E7:**

| Target | E4 | E7 |
|---|---|---|
| t_firms | −0.05 / −0.04 / 0.04 | **0.52 / 0.75 / 0.15** |
| t_aai | 0.78 / 0.85 / 0.56 | 0.79 / 0.86 / 0.59 |
| t_no2 | 0.37 / 0.34 / 0.35 | 0.35 / 0.31 / 0.33 |
| t_co | 0.11 / 0.09 / 0.06 | 0.14 / 0.17 / 0.07 |
| t_ch4 | −0.06 / −0.04 / 0.01 | 0.03 / 0.06 / 0.06 |

**Per-site RMSE change vs E4** (each site unseen when evaluated): sites better / worse are `t_firms` 62 / 19, `t_aai` 48 / 33, `t_ch4` 46 / 30, `t_no2` 39 / 39, `t_co` 38 / 43.

**Exclusion check (MCRMSE):**

| Sites removed (largest `t_firms` gains first) | E4 | E7 | Δ |
|---|---|---|---|
| None | 0.9155 | 0.8834 | −0.032 |
| Top 3 | 0.8718 | 0.8579 | −0.014 |
| Top 10 | 0.8558 | 0.8536 | −0.002 |

**Verdict:**
- **The improvement over E4 does generalise to unseen sites.** It shows in all 15 outer folds and at most sites for `t_firms`, `t_aai` and `t_ch4`.
- **Its size depends on a few persistently active facilities**, mainly through `t_firms`, as found in E6.
- **Most of the gain is about site type rather than timing:** between-site correlation rises far more than within-site correlation.
- **Selection itself adds about 0.001–0.004 over a fixed chip set,** which is within fold noise.

## 5. Computational cost

| Run | XGBoost fits | Wall time (8 threads) | Relative to E4 |
|---|---|---|---|
| E4 (1 set, nested shrinkage) | 450 | ~100 s | 1× |
| One E6 set | 450 | 113–146 s | ~1.1–1.5× |
| **E7 (6 sets, nested selection + shrinkage)** | **2,700** | **763 s** (870 s under CPU contention) | **~7.6×** |

The cost grows linearly with the number of candidates: K × (inner folds + 1) × targets × outer folds fits. Two shortcuts are available:
- **Reuse saved runs.** Each candidate's nested run is exactly an E4/E6 run (verified bit-identical), so E7's selections can be rebuilt from the saved inner RMSEs at essentially no cost; the runner verifies this. In practice, per-target selection can be computed incrementally whenever a new single-set run exists.
- **Fewer candidates.** Dropping candidates that never win for any target (F2, and F1 except for `t_ch4`) would roughly halve the cost.

## 6. Correctness and reproducibility

| Check | Result |
|---|---|
| Same outer folds and seeds as E1–E6 | Hash `23886db1ec86` |
| Inner splits site-grouped and identical across candidates | Asserted in `nested_feature_set_cv` for every outer fold; identical to E4's saved inner folds |
| Candidate predictions = saved E4/E6 single-set runs | **Bit-identical for all six** (F0 = E4, F1–F5 = E6a–e) |
| Selections reproduced from saved E4/E6 inner RMSEs | Yes (independent cross-check) |
| No outer labels in selection, shrinkage or tuning | Structural (only the training partition is passed), plus a test that corrupts one outer fold's labels and missingness and confirms that fold's selections and predictions are bit-identical |
| Missing labels per target | Inner RMSE and outer scoring are masked per target; tested |
| No forbidden features | Guard tested |
| Chip cache reused, not re-extracted | Cache file timestamp asserted unchanged |
| E1–E6 outputs preserved | SHA-256 of all 175 earlier output files identical before and after (`reports/cv/E7_run_check_cv1.json`) |
| Repeated runs | Two full independent runs (the second without the checkpoint): **all 26 E7 prediction and metric files byte-identical** |
| Tests | 74 pass (9 new in `tests/test_selection.py`) |

## 7. Conclusions and recommendation

1. **Per-target selection works where there's a real signal:** chip features for `t_firms` and `t_aai`, chosen consistently. It falls back toward the base features for `t_no2` and `t_ch4` about a third of the time.
2. **E7 is not demonstrably better than E6-unmasked** (−0.001 MCRMSE, 9 of 15 folds) and costs about 5.5× more. Its value is mainly as a safeguard: it protects targets like `t_co` and `t_ch4` from feature sets that don't help them, and confirms by nested validation, not hindsight, that the chip features belong in the `t_firms` and `t_aai` models.
3. **Selection noise is now the limiting factor for the weak targets.** Ways to reduce it, all decided in inner CV only:
   - require a minimum inner advantage before departing from F0 (a "one-standard-error"-style rule);
   - pool inner RMSE across inner seeds;
   - average the candidate predictions instead of choosing one.
4. The `t_firms` and `t_aai` signal still rests on facility type and a few strongly active sites. The open question for any image-based next stage is **within-site, date-level signal**, which none of the tabular SWIR features has supplied so far.

## Artifacts

| File | Contents |
|---|---|
| `scripts/run_e7_target_selection.py` | Runner (selection, verification, comparisons, plots) |
| `src/obscura/selection.py` | `nested_feature_set_cv` |
| `outputs/oof/E7_selected_{shrunk,raw}_cv1_oof.parquet` | OOF predictions, shrunk and raw |
| `outputs/oof/E7_selected_with_sets_cv1_oof.parquet` | OOF predictions plus the set selected per row and target |
| `reports/cv/E7_selected_{shrunk,raw}_cv1_{fold_metrics,pooled_metrics,summary}.csv` | Per-target fold and pooled metrics |
| `reports/cv/E7_selections_cv1.csv` | Per (seed, fold, target): selected set, inner RMSE and α for every candidate, margins |
| `reports/cv/E7_{pooled,pooled_sd,per_seed_mcrmse,paired_mean_delta,paired_folds_better,paired_folds_worse,fold_mcrmse}_cv1.csv` | Comparison tables |
| `reports/cv/E7_{selection_frequency,selection_stability,selection_margin}_cv1.csv` | Stability |
| `reports/cv/E7_importance_cv1.csv`, `E7_importance_group_share_cv1.csv` | Importance of the selected models |
| `reports/cv/E7_{within_between_corr,per_site_summary,exclusion_check}_cv1.csv`, `E7_per_site_delta_vs_E4_cv1.csv` | Unseen-site checks |
| `reports/figures/e7_*.png` | Selection grid, frequencies, per-target RMSE, fold deltas |
