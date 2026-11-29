# OBSCURA E4: per-target shrinkage of XGBoost, chosen by nested site-grouped CV

*2026-11-27 · Run: `uv run python scripts/run_e4_shrinkage.py` (~100 s) · Full tables: [`reports/cv/E4_tables.md`](cv/E4_tables.md) · Earlier experiments: [`model_comparison.md`](model_comparison.md)*
*Tabular only. No test labels used, no test facilities identified, no image models.*

## TL;DR

- **Shrinkage helps.** Pooled OOF MCRMSE falls from **0.9389** (raw XGBoost, E3) to **0.9155** (E4), against a train-mean baseline of 1.0097.
  - Alpha was chosen *only* on inner site-grouped folds within each outer training partition, so 0.9155 is a valid estimate of performance on unseen sites. It is not an outer-fold choice made with hindsight.
- **It is consistent:**
  - E4 beats E3 in **13/15** outer folds; the two exceptions are +0.015 and +0.0003.
  - E4 beats the baseline in **15/15** folds.
  - E4 beats E3 on every seed: 0.913 / 0.916 / 0.917 vs 0.937 / 0.943 / 0.936.
- **The gain comes from the three weak targets.** Shrinkage turns their losses into roughly baseline performance:
  - `t_ch4`: 1.050 → 1.010.
  - `t_co`: 1.015 → 0.996.
  - `t_firms`: 1.069 → 1.013.
- **The strong targets are left essentially untouched:**
  - `t_aai`: 0.628 → 0.629, with alpha ≈ 1.
  - `t_no2`: 0.932 → 0.930, with alpha ≈ 0.7.
- **The selected alphas are stable and match each target's signal strength:**

  | Target | Median alpha | Spread across 15 choices |
  |---|---|---|
  | `t_aai` | 1.00 | std 0.03 |
  | `t_no2` | 0.70 | std 0.09 |
  | `t_co` | 0.40 | std 0.10 |
  | `t_ch4` | 0.20 | std 0.11 |
  | `t_firms` | 0.15 | std 0.12 |

  The mean alpha for each seed varies by no more than 0.08 for any target.
- **What this does *not* show:** shrinkage does not make `t_ch4`, `t_co` or `t_firms` meaningfully better than the train mean. E4 vs baseline is −0.001, −0.008 and −0.004, with only 8–10 of 15 folds better. Shrinkage *stops the damage*; it doesn't find new signal for those targets.

## Method

| | |
|---|---|
| Outer CV | The saved `data/processed/folds_v1.csv` (hash `23886db1ec86`): GroupKFold on `site_key`, 5 folds × seeds {0, 1, 2}, the same as E1–E3. |
| Inner CV | For each (seed, outer fold), **only the outer training partition** is split into 5 site-grouped GroupKFold folds, with `random_state = 1000·seed + outer_fold`. All 15 inner assignments are saved to `data/processed/E4_inner_folds_cv1.csv`. |
| Inner OOF | A fresh E3 XGBoost is fit on each inner training split and predicts the inner validation split. Every row is predicted out of fold. |
| Shrinkage | `pred = mean + α · (xgb − mean)` per target. For inner OOF rows, `mean` is the labelled mean of the inner training split that produced the prediction. For outer predictions, it is the labelled mean of the full outer training partition. |
| α selection | Grid 0.00, 0.05, …, 1.00 (21 values). For each target, choose the α with the lowest masked RMSE pooled over the inner OOF rows where *that* target is labelled. Ties go to the smaller α. |
| Outer prediction | A fresh XGBoost is fit on the complete outer training partition and predicts the outer validation partition. Both the raw and shrunk predictions are saved. |
| Model | E3 unchanged: XGBoost, 300 trees, lr 0.03, depth 4, `min_child_weight` 50, row and column subsample 0.8, λ 1. One model per target, each trained on that target's labelled rows. All 29 numerical features; `site_key`, `sample_id` and the targets are rejected by guards. |
| Leakage guard | `fit_nested_shrinkage()` is passed *only* the outer training rows. Inner folds, α, the means and the refit model are all derived inside it, and the outer validation rows only ever reach `predict()`. A test corrupts every label in one outer fold (values and missingness) and confirms that fold's α, means and predictions stay bit-identical. |

## Results

### Pooled OOF RMSE (mean of 3 seeds; ± = std over seeds)

| Model | t_ch4 | t_no2 | t_co | t_aai | t_firms | **MCRMSE** |
|---|---|---|---|---|---|---|
| Train-mean baseline | 1.0117 | 1.0052 | 1.0046 | 1.0100 | 1.0168 | 1.0097 ± 0.002 |
| E3 XGBoost raw | 1.0498 | 0.9319 | 1.0152 | **0.6284** | 1.0691 | 0.9389 ± 0.003 |
| **E4 XGBoost shrunk** | **1.0103** | **0.9300** | **0.9960** | 0.6286 | **1.0125** | **0.9155 ± 0.002** |

![Per-target RMSE before and after shrinkage](figures/e4_rmse_before_after.png)

### Fold-paired changes (15 outer folds; negative = E4 better)

| Target | E4 − E3: mean Δ (better/worse) | E4 − baseline: mean Δ (better/worse) |
|---|---|---|
| t_ch4 | **−0.040** (14/1) | −0.001 (8/5) |
| t_no2 | −0.004 (10/5) | **−0.075** (15/0) |
| t_co | **−0.021** (12/3) | −0.008 (10/5) |
| t_aai | +0.000 (3/4) | **−0.373** (15/0) |
| t_firms | **−0.056** (10/5) | −0.004 (8/4) |
| **MCRMSE** | **−0.024** (13/2) | **−0.092** (15/0) |

![Outer-fold comparison](figures/e4_outer_fold_comparison.png)

E4 is worse than E3 in two folds:
- Seed 0, fold 0: +0.015. This is also the hardest fold for the baseline (1.196). Shrinkage hurt `t_co` (+0.038), `t_firms` (+0.034) and `t_no2` (+0.019) there and helped `t_ch4` (−0.017). So for these validation sites, the raw model's variation carried real signal that shrinkage discarded.
- Seed 2, fold 2: +0.0003, effectively a tie. `t_no2` got worse (+0.031), cancelled out by gains on `t_ch4` (−0.033).

### Selected alpha

![Selected alpha distribution](figures/e4_alpha_distribution.png)

| Target | Mean | Std | Range | Median (IQR) | Times α = 0 / α = 1 | Seed means (0 / 1 / 2) |
|---|---|---|---|---|---|---|
| t_ch4 | 0.20 | 0.11 | 0.00–0.35 | 0.20 (0.20–0.28) | 2 / 0 | 0.17 / 0.20 / 0.23 |
| t_no2 | 0.68 | 0.09 | 0.45–0.80 | 0.70 (0.65–0.75) | 0 / 0 | 0.71 / 0.69 / 0.63 |
| t_co | 0.43 | 0.10 | 0.30–0.60 | 0.40 (0.35–0.50) | 0 / 0 | 0.39 / 0.45 / 0.46 |
| t_aai | 0.97 | 0.03 | 0.90–1.00 | 1.00 (0.95–1.00) | 0 / 8 | 0.97 / 0.98 / 0.97 |
| t_firms | 0.16 | 0.12 | 0.00–0.40 | 0.15 (0.08–0.25) | 3 / 0 | 0.15 / 0.19 / 0.14 |

Every individual selection is listed in `reports/cv/E4_alphas_cv1.csv`, and the full inner RMSE-vs-α curves are in `reports/cv/E4_inner_alpha_curves_cv1.csv`.

## Interpretation

### Which targets benefit

- **`t_ch4`, `t_co` and `t_firms` benefit, and from the same mechanism.**
  - The raw models spread their predictions widely (std about 0.4–0.5) while barely correlating with the truth on unseen sites (r ≈ 0.05–0.14, see E1–E3).
  - Shrinking by 60–85% removes most of that unsupported variance. Their RMSE moves from clearly worse than the mean to roughly equal to it.
  - For `t_co`, E4 edges just below the baseline (0.996 vs 1.005). That is a small but plausible sign of a weak real signal, which matches its intermediate alpha of about 0.4.
  - For `t_ch4` and `t_firms`, the result is indistinguishable from predicting the mean.
- **`t_no2` sees a marginal benefit:** −0.004, better in 10 of 15 folds. The model has real signal, so only light shrinkage (α ≈ 0.7) is selected, and the gain is within noise.
- **`t_aai` doesn't benefit, as expected.** Its signal transfers well across sites, so alpha ≈ 1 (exactly 1 in 8 of 15 cases) and RMSE is unchanged.

So shrinkage behaves like an automatic, per-target judgement of how much the model can be trusted on new sites. That makes it a useful safety layer for any later model.

### Are the selected alphas stable?

**Yes.**
- **Each target's alphas stay within a narrow band:** std 0.03–0.12, with ranges that never overlap between the strong group (`t_aai`, `t_no2`) and the weak group (`t_ch4`, `t_firms`).
- **Seed means differ by no more than 0.08 for any target,** so the choice isn't an artefact of one fold layout.
- **`t_firms` is the least stable:** it ranges from 0.00 to 0.40 and hit α = 0 three times. That fits a zero-inflated target whose rare high values are concentrated in a few sites, so the inner folds see very different amounts of fire activity.

### Is the inner selection well calibrated?

As a diagnostic only, I computed the single α per target that would minimise *pooled outer* RMSE in hindsight. This uses outer labels, so it is **not** a score and was not used for anything.
- For `t_ch4` (0.20), `t_co` (0.40) and `t_aai` (1.00), it matches the inner-CV median exactly.
- For `t_no2` (0.80 vs 0.70) and `t_firms` (0.30 vs 0.15), inner CV was slightly *more* conservative.

Inner selection therefore lands close to the best value and tends to over-shrink rather than under-shrink. That is the safer direction for unseen test facilities, which the EDA showed are shifted relative to train.

### Are improvements consistent across outer folds?

- **Overall, yes:** E4 beats E3 in 13 of 15 folds (mean −0.024, std 0.024) and the baseline in 15 of 15.
- **By target, `t_ch4` is the most consistent:** better in 14 of 15 folds.
- **`t_firms` has the largest mean gain (−0.056) but the noisiest:** better in only 10 of 15 folds, with a paired std of 0.10. A few folds with high fire activity reward the raw model's variance.
- **As a reference point:** in the E1–E3 report, the per-target model choice made in hindsight (XGBoost for `t_no2` and `t_aai`, the mean for the rest) scored ≈ 0.919. E4 reaches 0.9155 *without* any hindsight choice, so it is the more trustworthy number and slightly better.

## Reproducibility and correctness checks

| Check | Result |
|---|---|
| Same outer folds as E1–E3 | Folds hash `23886db1ec86` asserted for the baseline, E4 raw and E4 shrunk. |
| E4 raw predictions = saved E3 OOF predictions | Bit-identical (asserted in the run). |
| E1–E3 outputs not modified | SHA-256 of all 18 E1–E3 files identical before and after (`reports/cv/E4_run_check_cv1.json`). |
| Re-run determinism | Two full runs gave byte-identical files for all 13 E4 data files (OOF, metrics, alphas, curves, inner folds). |
| Tests | 40 pass (13 new in `tests/test_shrinkage.py`). |

The new tests cover:
- **Nested site separation:** inner folds are site-grouped, contain only outer training rows, and share no sites with the outer validation fold.
- **Missing labels per target:** garbage predictions at rows with no label don't move that target's α, and other targets' α curves are unchanged.
- **Training-mean isolation:** the mean equals the labelled mean of the partition, and corrupting an outer fold's labels leaves its α, means and predictions bit-identical.
- **Shrinkage maths:** the formula, recovery of a known optimum (0.30 / 0.85), row-specific inner means, the tie rule, and the 21-point grid.
- **End to end:** raw predictions equal a plain model's, and shrunk predictions equal `mean + α·(raw − mean)` using the logged α and mean.

## Recommended next steps

1. **Treat E4 (0.9155) as the new tabular reference.** Wrap every future model (tuned GBMs, image embeddings, fusion) in the same nested shrinkage, so the weak targets can't regress.
2. **Find real signal for `t_ch4`, `t_co` and `t_firms`:** a hurdle model for `t_firms`, transferable-only feature sets, and stronger regularisation. Shrinkage can only remove noise; these targets need new information to get below the mean.
3. **Optional refinement:** a finer α grid, or continuous α from the inner OOF closed form. Expected gain is tiny given how flat the curves are near the optimum.

## Artifacts

| File | Contents |
|---|---|
| `outputs/oof/E4_xgb_raw_cv1_oof.parquet` / `E4_xgb_shrunk_cv1_oof.parquet` | Outer OOF predictions (`sample_id`, `seed`, `fold`, `pred_<target>`) |
| `outputs/oof/E4_xgb_raw_and_shrunk_cv1_oof.parquet` | Raw and shrunk predictions side by side, plus the α applied to each row |
| `reports/cv/E4_xgb_{raw,shrunk}_cv1_{fold_metrics,pooled_metrics,summary}.csv` | Per-fold and pooled RMSE per target and MCRMSE |
| `reports/cv/E4_alphas_cv1.csv` | α per (seed, outer fold, target), inner RMSE at the chosen α / α=0 / α=1, training mean, inner labelled count |
| `reports/cv/E4_alpha_stability_cv1.csv` | Alpha stability summary per target |
| `reports/cv/E4_inner_alpha_curves_cv1.csv` | Inner RMSE for each α (15 × 5 × 21 rows) |
| `data/processed/E4_inner_folds_cv1.csv` | Inner fold assignment for every (seed, outer fold) |
| `reports/figures/e4_*.png` | The three figures above |

Code: `src/obscura/shrinkage.py` (nested selection), `scripts/run_e4_shrinkage.py` (runner, checks, plots), `src/obscura/reporting.py` (shared tables). `cv.py` gained `assemble_cv_result`, and E3 was verified bit-identical after the refactor.
