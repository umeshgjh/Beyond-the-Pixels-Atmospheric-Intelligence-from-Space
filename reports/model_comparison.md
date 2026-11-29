# OBSCURA: first tabular models (E1–E3) vs train-mean baseline

*2026-11-27 · Run: `uv run python scripts/run_experiments.py` (~60 s on 8 threads) · Full auto-generated tables: [`reports/cv/comparison_tables.md`](cv/comparison_tables.md)*
*No test labels used, no test facilities identified, no image models.*

## TL;DR

- **All three GBMs beat the train-mean baseline** on pooled OOF MCRMSE: **E3 XGBoost 0.9389**, E1 LightGBM 0.9429, E2 LightGBM without site constants 0.9435, against a baseline of 1.0097. That is roughly 7% lower. Each GBM beats the baseline in 14 or 15 of the 15 folds.
- **Nearly all of the gain comes from one target, `t_aai`**, where RMSE falls from 1.01 to 0.63 and every fold improves. `t_no2` improves modestly, from 1.005 to about 0.93, in 13–14 of 15 folds.
- **`t_ch4`, `t_co` and `t_firms` get worse than predicting the mean**: about +0.04, +0.01 to +0.02, and +0.05 respectively. For these targets the models output noise that doesn't transfer to unseen sites.
- **Dropping the site-constant features (`elevation`, `slope`) makes no measurable difference overall**: 0.9435 vs 0.9429, with E2 better in only 7 of 15 folds. It helps `t_no2` slightly and hurts `t_ch4` slightly, and both effects are within noise.
- **XGBoost and LightGBM are effectively tied.** With matched shallow settings they make nearly the same predictions. E3's 0.004 edge is about the size of the variation between seeds.

## Setup

| | |
|---|---|
| Folds | `data/processed/folds_v1.csv`: GroupKFold on `site_key`, 5 folds × seeds {0, 1, 2}, 81 sites, hash `23886db1ec86`. The same file is loaded (never regenerated) for every experiment, and the runner asserts that all results share the same hash. |
| Metric | `obscura.metrics`: masked RMSE per target over that target's labelled rows, then the mean of the five. |
| Per-target models | `obscura.models.PerTargetModel`: one independent regressor per target, each trained only on the rows where *that* target is labelled. For example, `t_ch4` uses about 890 training rows per fold and `t_aai` about 2,570. |
| Features | E1/E3: all 29 numerical columns of `test.csv`. E2: 27, dropping `elevation` and `slope`, the two features the EDA found to be 100% constant within a site. `site_key`, `sample_id` and the targets are rejected by guards in both the model and `cross_validate`, and this is tested. |
| Preprocessing | None is fitted. Trees handle NaN natively and don't care about feature scale, so nothing is learned outside the training fold. The baseline mean is computed on the training fold only. |
| LightGBM | 300 trees, lr 0.03, `num_leaves` 15, `max_depth` 4, `min_child_samples` 50, row and column subsample 0.8, λ 1, `deterministic=True`. |
| XGBoost | 300 trees, lr 0.03, `max_depth` 4, `min_child_weight` 50, row and column subsample 0.8, λ 1, `hist`. |
| Seeds | The CV seed also sets the model's `random_state`. Re-running E1 reproduced its OOF predictions bit for bit. |

The hyperparameters are a deliberately conservative first guess. There was no search and no early stopping. Early stopping would need an inner group split, which we'll add only if tuning turns out to be worth it.

## Results

### Pooled OOF RMSE (mean over 3 seeds; ± = std over seeds)

| Model | t_ch4 | t_no2 | t_co | t_aai | t_firms | **MCRMSE** |
|---|---|---|---|---|---|---|
| train-mean baseline | **1.0117** | 1.0052 | **1.0046** | 1.0100 | **1.0168** | 1.0097 ± 0.002 |
| E1 LightGBM, all 29 | 1.0497 | 0.9399 | 1.0255 | 0.6300 | 1.0692 | 0.9429 ± 0.003 |
| E2 LightGBM, no site constants (27) | 1.0608 | 0.9347 | 1.0238 | **0.6277** | 1.0703 | 0.9435 ± 0.004 |
| E3 XGBoost, all 29 | 1.0498 | **0.9319** | 1.0152 | 0.6284 | 1.0691 | **0.9389** ± 0.003 |

Per-seed MCRMSE was E1 0.939 / 0.944 / 0.946, E2 0.938 / 0.943 / 0.949, and E3 0.937 / 0.943 / 0.936. The ranking between the GBMs changes from seed to seed, while every GBM stays well ahead of the baseline (1.009 / 1.008 / 1.012) on every seed.

### Fold-paired change vs baseline (15 folds; negative = better)

Each fold compares the two models on exactly the same validation rows, so these differences have far less noise than the raw fold scores, which range from 0.86 to 1.20 for the baseline.

| Target | E1 Δ (folds better) | E2 Δ (folds better) | E3 Δ (folds better) |
|---|---|---|---|
| t_ch4 | +0.039 (1/15) | +0.050 (2/15) | +0.039 (1/15) |
| t_no2 | −0.064 (13/15) | −0.069 (14/15) | −0.071 (13/15) |
| t_co | +0.022 (5/15) | +0.022 (7/15) | +0.014 (6/15) |
| t_aai | **−0.372 (15/15)** | **−0.375 (15/15)** | **−0.374 (15/15)** |
| t_firms | +0.052 (7/15) | +0.061 (4/15) | +0.053 (7/15) |
| **MCRMSE** | −0.065 (14/15) | −0.062 (15/15) | −0.068 (14/15) |

## Interpretation

### Which targets improve, and why

**`t_aai` is the one target with strong signal that transfers across sites.** OOF correlation is 0.78 overall and 0.85 between site means. The model is learning "bright, bare, dry surface → high aerosol index" from `b12_mean`, `bi` and `b11_mean`, which together carry more than 50% of the gain. That matches the EDA finding that `t_aai` tracks the bare-soil and SWIR-bright fraction. The relationship is physical (dust and surface albedo), not an identifier of particular sites, so it carries over to unseen sites. Within-site correlation is also decent at 0.55, so the model tracks changes over time as well as site type.

**`t_no2` has a modest real signal.** The correlation is 0.36–0.38, about equally between and within sites, led by `wind_speed`, which carries 14–16% of the gain. Higher wind disperses the plume, which is the physically expected direction. Temperature and vegetation indices add a little.

**`t_ch4`, `t_co` and `t_firms` show no usable transferable signal.** The OOF predictions have a standard deviation of 0.37–0.52, but correlate with the truth at only r = 0.05–0.14, and within-site correlation is about 0.03. Predicting variation that isn't real adds error, so RMSE ends up worse than the mean. These models also give the most gain to site-level features (`slope`, `elevation`, `ohi`, `awei`). They are fitting what distinguishes the training sites, which then fails on held-out facilities. This is exactly the memorisation risk the EDA flagged, and it shows up as a loss in grouped CV, which is the point of grouping.

A diagnostic fitted on the OOF predictions themselves (so not a valid score) found the RMSE-optimal blend between model and mean. The model weight is about 0.2 for `t_ch4`, 0.3–0.4 for `t_co` and `t_firms`, 0.8 for `t_no2`, and about 1.0 for `t_aai`. In other words, the weak targets need heavy shrinkage or much stronger regularisation, not a different algorithm.

### Does excluding site-constant features help?

**Not measurably, at least at this level of regularisation.**

- Overall, E2 − E1 = +0.002 MCRMSE (std 0.013 over the paired folds), with E2 better in 7 of 15 folds. That is a coin flip.
- By target, `t_no2` is slightly better without them (−0.005) and `t_ch4` slightly worse (+0.011). `t_aai`, `t_co` and `t_firms` are unchanged within noise.
- **Why so little effect:** dropping `elevation` and `slope` doesn't remove the model's ability to identify sites. The chip-mean spectral indices are 73–89% between-site variance, according to the EDA. In E2 the importance simply moves to `awei`, `ohi`, `bi` and `b11_mean`. Site identity can still be inferred from those features, so the memorisation on weak targets continues.
- **Implication:** the site-constant problem is broader than two columns. Removing more features is a blunt tool. More promising are regularisation and shrinkage for the weak targets, and per-target feature sets. For example, `t_aai` *needs* the SWIR and brightness features, while `t_ch4` may do better with weather and month only.

### XGBoost vs LightGBM

The difference is small and matches the settings. Both are depth-4 trees with large minimum leaf sizes, so their predictions are nearly identical; per-target feature importances agree almost exactly. E3's 0.004 lead comes mostly from `t_co` (1.015 vs 1.026) and `t_no2`. It is about the size of the seed-to-seed spread (±0.003), so we don't treat it as a real ranking.

## Caveat: what a per-target choice could achieve (selected on CV, not a validated score)

Using E3 for `t_no2` and `t_aai` and the train mean for the other three would give a pooled OOF MCRMSE of **≈ 0.919**. Because that choice was made by looking at these same CV results, the number is optimistic. It is shown only to size the opportunity: about 0.02 MCRMSE is being lost to noise on the weak targets.

## Recommended next steps (tabular, before any imaging work)

1. **Per-target shrinkage toward the training-fold mean**, with the blend weight chosen by an *inner* site-grouped split inside each training fold. That keeps it valid under the outer CV and addresses the losses on `t_ch4`, `t_co` and `t_firms` directly.
2. **Stronger regularisation for the weak targets**: fewer trees, larger minimum leaves, fewer features. Use a small per-target grid, not a broad search.
3. **Per-target feature sets.** Start with a "transferable-only" set (weather, month, cloud) for `t_ch4`, `t_co` and `t_firms`, versus the full set.
4. **A hurdle model for `t_firms`**, which is 83% at the floor value, as planned in the EDA.
5. Optionally, a variant of E2 that also drops the chip-mean indices with more than 80% between-site variance, to settle the memorisation question directly.

## Artifacts

| File | Contents |
|---|---|
| `outputs/oof/<exp>_cv1_oof.parquet` | OOF predictions: `sample_id`, `seed`, `fold`, `pred_<target>` (3 × 3,218 rows) |
| `reports/cv/<exp>_cv1_fold_metrics.csv` | Per-(seed, fold) RMSE and labelled count for each target, plus MCRMSE |
| `reports/cv/<exp>_cv1_pooled_metrics.csv` | Pooled OOF metrics per seed |
| `reports/cv/<exp>_cv1_summary.csv` | Pooled mean/std over seeds; fold mean/std/min/max |
| `reports/cv/<exp>_cv1_importance.csv` | Per-fold gain share per feature and target |
| `reports/cv/<exp>_cv1_meta.json` | Folds hash, features, hyperparameters, runtime |
| `reports/cv/comparison_tables.md` | All tables above, auto-generated |

Code: `src/obscura/models.py` (per-target wrapper, parameters), `src/obscura/cv.py` (`cross_validate`, `save_cv_result`), `scripts/run_experiments.py`. Tests: `tests/test_models.py` (per-target label masking, forbidden-feature guards, determinism), plus the existing fold and metric tests. 27 tests pass.
