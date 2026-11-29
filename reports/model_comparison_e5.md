# OBSCURA E5: hurdle model for `t_firms`

*2026-11-27 · Run: `uv run python scripts/run_e5_hurdle.py` (~40 s) · Full tables: [`reports/cv/E5_tables.md`](cv/E5_tables.md) · Earlier: [E1–E3](model_comparison.md), [E4](model_comparison_e4.md)*
*Tabular only. No test labels, no attempt to identify test facilities, no image models.*

## TL;DR: negative result

**The hurdle model does not improve on E4 for `t_firms`.**

- **Pooled OOF RMSE:** E5 scores **1.0144**, against **1.0125** for E4 shrunk regression and 1.0168 for the train-mean baseline. The differences between E5, E4 and the baseline are within seed noise (std 0.009–0.013).
- **Across the 15 outer folds:** E5 is better than E4 in only **5 of 15** folds (mean Δ +0.0005, std 0.014), and better than the train mean in 8 of 15. That isn't a consistent improvement.
- **Overall MCRMSE:** swapping E5's `t_firms` into E4 gives 0.9158, against E4's 0.9155. Not helpful.
- **Without nested calibration and shrinkage, the pure hurdle model is worse than plain regression:** 1.0791 against E3's 1.0691. Calibration and shrinkage chosen in inner CV only pull it back to roughly the mean.
- **Why:** the hurdle split is the right *shape* for this target, but there is no transferable signal for either stage.
  - **Stage 1 (is there activity?):** mean outer-fold AUC is **0.62**, ranging from 0.41 to 0.85. Telling unseen sites apart scores an AUC of 0.58–0.61, and within-site timing scores **0.51–0.53**, which is chance.
  - **Stage 2 (how intense?):** OOF correlation is **0.19**. RMSE is 0.733, barely below the 0.746 of predicting the training activity mean.

  Whether a facility flares is mostly a property of the facility, and the 29 tabular features don't reveal it for sites the model hasn't seen.

## 1. Target inspection (before modelling)

| Property | Value |
|---|---|
| Labelled / missing | 3,218 / **0**. `t_firms` has no missing labels; the code still masks NaN. |
| Floor value | **−0.439** exactly (all values are quantised to 3 decimals) |
| Rows at floor | **2,657 (82.6%)** |
| Next value above floor | −0.413 (gap 0.026). Only 6 rows lie between −0.439 and 0. |
| Above-floor rows | 561 rows, 490 distinct values. Median 2.21, IQR 1.75–2.61, range −0.41 to 3.37, **left-skewed** (skew −0.99), consistent with a log-type intensity transform. |
| Floor consistent across sites? | **Yes.** Every one of the 79 sites with any floor rows has its minimum at exactly −0.439. The other 2 sites are active on every date. |
| Site structure | 31 sites (1,117 rows) are **never** active; 2 sites are always active. Of the 561 active rows, 462 (82%) come from the 15 most active sites. For above-floor intensity, 43% of the variance is between sites. |

The floor is detected inside each training partition by `detect_floor()`: the minimum labelled value, accepted only if at least 20% of labels sit there. It came out as −0.439 in all 15 outer training partitions (logged in `E5_selections_cv1.csv`). The threshold is never hard-coded.

![t_firms distribution](figures/e5_t_firms_distribution.png)

## 2. Method

| | |
|---|---|
| Stage 1 | XGBoost classifier for P(y > floor), trained on all labelled rows of the training partition. E3 settings, except `min_child_weight` is 7 instead of 50. For log-loss, `min_child_weight` is a hessian sum, p(1−p) ≈ 0.14 per row at the 17% base rate, so 7 keeps the same ~50 rows per leaf as E3. No class reweighting, so probabilities stay interpretable. |
| Stage 2 | XGBoost regressor with E3 settings unchanged, trained only on above-floor rows (350–530 per outer partition). |
| Combination | `pred = p·μ + (1 − p)·floor`, the expected value of the mixture, which is the RMSE-optimal point prediction. |
| Nested selection | Inside each outer training partition only: 5 site-grouped inner folds (the same assignments as E4, verified identical), producing inner OOF values of p and μ. Two calibration options were compared: **none** and **Platt scaling**, a logistic fit on logit(p) using the inner OOF predictions. Each was combined with **shrinkage toward the training mean** over the E4 grid of α from 0 to 1 in steps of 0.05. The pair with the lowest inner OOF RMSE was chosen, with ties going to the simpler option. |
| Outer prediction | Both stages are refit on the full outer training partition. The inner-fitted calibrator and α are applied to the outer validation predictions. |
| Folds and seeds | The saved `folds_v1.csv` (hash `23886db1ec86`), seeds {0, 1, 2}, the same as E1–E4. |
| Comparators | Read from the saved E3 / E4 / train-mean OOF files, so the comparison uses identical rows and folds. |

**What was selected:** Platt calibration in 14 of 15 outer folds, with α = 1.0 in 12 of those 14 (0.9 in the other two). In the remaining fold (seed 2, fold 3), no calibration was chosen, with α = 0.35.

The fitted Platt slopes are **close to zero, and sometimes negative** (−0.30 to +0.39). In other words, inner CV found that the classifier's ranking of rows barely transfers to held-out sites. It replaced p with something close to the base rate, so the shrinkage happened through calibration instead of α. The result is the same: almost all of the stage-1 signal gets discarded.

## 3. Results

### Pooled OOF `t_firms` RMSE (mean of 3 seeds)

| Method | RMSE | std over seeds |
|---|---|---|
| Train-mean baseline | 1.0168 | 0.0045 |
| XGBoost regression (E3) | 1.0691 | 0.0226 |
| **E4 shrunk regression** | **1.0125** | 0.0086 |
| E5 hurdle, raw (p uncalibrated, α = 1) | 1.0791 | 0.0306 |
| **E5 hurdle, nested calibration + shrinkage** | 1.0144 | 0.0125 |

### Fold-paired comparisons (15 outer folds; negative = first method better)

| Comparison | Mean Δ | Std Δ | Better / worse |
|---|---|---|---|
| E5 final vs E4 | +0.0005 | 0.014 | **5 / 10** |
| E5 final vs E3 | −0.056 | 0.106 | 9 / 6 |
| E5 final vs train-mean | −0.003 | 0.022 | 8 / 7 |
| E5 raw vs E3 | +0.007 | 0.042 | 7 / 8 |

![Outer-fold comparison](figures/e5_outer_fold_comparison.png)

### Floor vs above-floor rows (diagnostic only; not the metric)

| Method | Overall | Floor rows (82.6%) | Above-floor rows (17.4%) |
|---|---|---|---|
| Train-mean | 1.017 | 0.449 | 2.231 |
| E3 regression | 1.069 | 0.652 | **2.130** |
| E4 shrunk | **1.013** | 0.454 | 2.214 |
| E5 hurdle raw | 1.079 | 0.629 | 2.192 |
| E5 hurdle final | 1.014 | **0.432** | 2.240 |

![Floor split](figures/e5_floor_split_rmse.png)

Every method sits on the same trade-off:
- Unshrunk models (E3, E5 raw) predict activity more often. That reduces error on active rows by about 0.1 but costs about 0.2 on the 4.7× more numerous floor rows.
- The shrunk models land near the mean.
- E5 final is slightly better on floor rows and slightly worse on active rows than E4, which nets out to a tie.
- None of them gets meaningfully closer on active rows. RMSE there stays above 2.1, which is still about the distance from the floor to typical intensity. **No model can tell which unseen-site rows are active.**

### Stage-1 classifier diagnostics (outer folds)

| Diagnostic | Mean over 15 folds | Range |
|---|---|---|
| Base rate (fraction active) | 0.175 | 0.045–0.349 |
| AUC (raw p) | **0.62** | 0.41–0.85 |
| Log-loss raw → calibrated | 0.525 → 0.496 | |
| Brier raw → calibrated | 0.161 → 0.151 | |
| Telling unseen sites apart: AUC for "does this site ever flare?" | 0.58–0.61 (per seed) | |
| Within-site AUC, demeaned p, 48 mixed sites | **0.51–0.53** (per seed) | |

![Reliability](figures/e5_calibration_reliability.png)

- **The raw classifier is overconfident:** above P = 0.3, the observed active fraction stays flat at about 0.27–0.36.
- **Calibration reduces log-loss and Brier score,** but only by compressing about 77% of predictions into the 0.1–0.2 bin, which is close to predicting the base rate everywhere.
- **The classifier can't predict which dates a site will flare on** (within-site AUC ≈ 0.5). It has only weak knowledge of which kinds of site flare.

### Stage-2 diagnostics

On above-floor outer rows, μ(x) has RMSE 0.733 and correlation 0.19 with the truth. Predicting the training partition's mean active intensity scores RMSE 0.746. Stage 2 adds almost nothing.

## 4. Interpretation

1. **The hurdle structure is correct for this target but doesn't help here.** The target really is a sharp mass point at −0.439 plus a continuous intensity distribution, and a hurdle model is the natural way to describe it. A better model shape can't create signal, though, and both stages are close to uninformative on unseen sites.
2. **The bottleneck is detection at new sites.** Activity is overwhelmingly a facility property: 31 sites never flare, and the 15 most active sites produce 82% of the active rows. Neither the site-constant features nor the weather and spectral features identify flaring facilities in a way that transfers, and nothing predicts which dates an active site will flare on.
3. **Inner CV selection behaved sensibly.** It detected that the classifier's ranking doesn't transfer (Platt slopes ≈ 0) and fell back to roughly "base rate × conditional mean". That's why E5 final lands next to the train mean, as E4 does. This is the safe outcome, not a gain.
4. **Honest verdict:** E5 does not improve `t_firms` consistently on the outer folds, so **E4 remains the reference** (5-target MCRMSE 0.9155). I wouldn't adopt the hurdle model for submission based on this evidence.

## 5. What might actually help `t_firms` (not done here)

- **Information about the chips.** Flares are hot point sources. Sentinel-2's SWIR bands (B11, B12) can show active flares as saturated or very bright pixels, which a chip-*mean* index dilutes. Features such as the per-chip maximum or 99th percentile of B12, or counts of hot pixels, are the most promising next step. They're still tabular, using `data/processed/chip_stats.parquet` or a new extraction, and they don't need deep learning.
- **Keep the hurdle code.** It is tested and ready, and if a stage-1 feature with real transferable signal appears, the hurdle structure is where it would pay off.

## 6. Correctness and reproducibility

| Check | Result |
|---|---|
| Same outer folds as E1–E4 | Hash `23886db1ec86` |
| Inner folds | Identical to E4's saved inner assignments (asserted) |
| Outer labels never used for selection | `fit_nested_hurdle()` receives only outer training rows. A test corrupts one outer fold's labels and missingness and confirms that fold's selections and predictions are bit-identical. |
| E1–E4 outputs unchanged | SHA-256 of all 49 protected files identical before and after (`reports/cv/E5_run_check_cv1.json`) |
| Determinism | Three full runs; all 17 E5 data files byte-identical |
| Tests | 52 pass (12 new in `tests/test_hurdle.py`) |

The new tests cover:
- **Floor detection:** exact value, NaN ignored, rejection of continuous targets, a value just above the floor counted as active, and the real-data floor (−0.439, n = 2,657).
- **Prediction construction:** mixture expectation, and the logged p, μ, floor, mean and α reproducing the final predictions exactly.
- **Missing labels:** stage 1 sees only labelled rows, stage 2 only labelled above-floor rows, missing rows aren't scored but are still predicted, and degenerate partitions are handled.
- **Leakage:** inner folds are site-grouped within the partition, the training mean is isolated, and outer labels have no influence on their own fold.
- **Calibration:** Platt scaling fixes deliberately miscalibrated probabilities.

## Artifacts

| File | Contents |
|---|---|
| `outputs/oof/E5_hurdle_full_cv1_oof.parquet` | Per row and seed: y, p_raw, p_cal, μ, floor, fold mean, hurdle raw / final predictions, and the E3, E4 and train-mean predictions alongside |
| `outputs/oof/E5_hurdle_{raw,final}_cv1_oof.parquet` | Predictions in the standard OOF format |
| `reports/cv/E5_fold_metrics_all_methods_cv1.csv` | Per-fold RMSE (overall, floor, above-floor) for all 5 methods |
| `reports/cv/E5_pooled_metrics_all_methods_cv1.csv` | Per-seed pooled versions of the above |
| `reports/cv/E5_hurdle_{raw,final}_cv1_*.csv` | Standard fold and pooled metric files |
| `reports/cv/E5_selections_cv1.csv` | Calibration choice, α, Platt coefficients, training floor and counts, inner RMSE per outer fold |
| `reports/cv/E5_inner_curves_cv1.csv` | Inner RMSE vs α for each calibration option |
| `reports/cv/E5_classifier_diagnostics_cv1.csv` | AUC, log-loss, Brier (raw and calibrated), and stage-2 RMSE and correlation per fold |
| `reports/cv/E5_classifier_site_diagnostics_cv1.csv` | Between-site and within-site discrimination |
| `reports/cv/E5_calibration_reliability_cv1.csv` | Reliability bins |
| `reports/cv/E5_target_inspection_cv1.json`, `E5_t_firms_site_activity_cv1.csv` | Target inspection |
| `reports/figures/e5_*.png` | Distribution, outer folds, reliability, floor split, selections |

Code: `src/obscura/hurdle.py`, `scripts/run_e5_hurdle.py`, `tests/test_hurdle.py`. `CVResult.summary()` now infers its target list, so single-target results work. All earlier outputs were verified unchanged.
