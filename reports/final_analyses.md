# Final-stage analyses (after E9)

These read-only analyses were run on the saved out-of-fold (OOF) predictions after the final
submissions were built. Scripts: [`scripts/analysis/`](../scripts/analysis/README.md). None of
them trains a predictive model; none uses test labels (which are not available). Each had an
acceptance rule fixed before its results were seen.

"Shift-weighted" metrics weight each training row by a density ratio P(test|x)/P(train|x) from a
train-vs-test classifier trained on features only (`adv.py`). "Test-like sites" are the 16
training sites with the highest mean weight.

## 1. Where the CV-to-leaderboard gap comes from (`adv.py`, `preds.py`, `resid.py`)

- Domain classifier (`adv.py`): XGBoost on 120 features; positive class = test rows, negative
  class = training rows; 5-fold out-of-fold predictions with training rows grouped by site but
  test rows assigned to folds at random (test rows have no site identifier, and inferring one is
  not allowed). Its AUC is 0.889, with `elevation` carrying 24 % of the gain.
- **This AUC is not a valid estimate of transferable shift.** Rows from the same test facility
  fall on both sides of each split, so the classifier partly recognises test sites it has already
  seen. A properly site-separated train-vs-test AUC cannot be computed. The available
  site-separated comparison is the null check in `iw.py` (section 6): separating two random
  halves of the *training* sites gives 0.981 with random row splits but 0.584 with site-grouped
  splits. The 0.889 is therefore used only qualitatively, and to derive heuristic density-ratio
  weights for training rows, which are always predicted by a classifier that never saw their own
  site.
- Shift-weighted OOF MCRMSE: train mean 1.192, E4 1.110, E6 (masked) 1.117, E6 (unmasked) 1.112,
  E7 1.107. E7 remains the most robust tabular model under this view.
- The gap is concentrated in `t_no2` and `t_co` (shift-weighted RMSE about 1.47 and 1.55 vs about
  0.94 and 0.99 unweighted). On test-like sites E7 under-predicts them by about +0.41 / +0.43, but
  these site-level offsets are not predictable from site-mean features (leave-one-site-out
  R^2 = -0.03 / -0.14).

## 2. Calibration of E7 for `t_no2` / `t_co` (`calib.py`) - rejected

Linear recalibration and a ridge residual model, cross-fitted on other folds or other sites, were
worse than E7 on ordinary RMSE for every seed (0-5 of 15 folds better). Rejected under the
pre-registered rule.

## 3. Fixed global E7-E9 blend (`blend.py`, `blend_avg.py`) - adopted at 20 %

| E9 weight | 0 % (E7) | 5 % | 10 % | 15 % | **20 %** | 25 % | 100 % (E9) |
|---|---|---|---|---|---|---|---|
| OOF MCRMSE | 0.8834 | 0.8813 | 0.8797 | 0.8785 | **0.8778** | 0.8774 | 0.9211 |

At 20 %: better on all 3 seeds, 13 of 15 folds, and both shift views; best fold contributes 19 %
of the gain. With seed-averaged predictions (as in the final pipeline) E7 0.8756 -> 0.8714. The
gain (about 0.004-0.006) is about the size of E7's seed-to-seed SD (0.0054); 20 % was chosen at
the start of the plateau, from the whole curve.

## 4. Target-specific E7-E9 weights (`tsblend.py`) - rejected

Leave-one-seed-out: 0.8776 vs 0.8778 for the global 80:20 blend (+0.0002), 2 of 3 held-out seeds,
10 of 15 folds; chosen weights unstable for `t_aai` (0.20-0.30) and `t_firms` (0.15-0.30).
Site-disjoint check: worse than 80:20 (6 of 15 folds better).

## 5. Adding E1 (LightGBM) to the blend (`e1blend.py`) - rejected

Every leave-one-seed-out rotation selected 0 % E1; MCRMSE rises monotonically with E1's weight
(0.8779 -> 0.8813 at 20 %), mainly from `t_firms`.

## 6. Importance-weighted training feasibility (`iw.py`) - not pursued

- AUC protocol: with training rows not grouped by site the AUC rises to 0.979; a null test
  (two halves of the training sites) gives 0.981 with random rows vs 0.584 site-grouped, so site
  memorisation alone can produce high AUC.
- Weights are concentrated: effective sample size 387 of 3,218 (top 10 sites carry 72 % of the
  weight) with 99th-percentile capping; ESS varies 296-841 across site partitions.
- `t_ch4`'s 1,113 labels shrink to an effective 149.
- The errors look like site-level offsets plus unencoded time shift, which reweighting on x cannot
  correct. Not implemented.

## 7. Temporal structure (`temporal.py`) - not feasible

The data contains only a month-of-year encoding (no year or date; identifying dates is
prohibited by the competition rules). Train and test have the same month mix (total variation
distance 0.04). Month explains 0.1-3 % of target variance (site explains 32-64 %); site-specific
seasonality is worse than none in leave-one-out tests except for `t_aai`. A true temporal
validation cannot be constructed.

## 8. Ensemble robustness (`robust.py`) - stop

- E7 and E9 residuals are 0.86-0.95 correlated (site-mean residuals 0.88-0.95).
- The 80:20 blend improves 55 of 81 sites (12 of 16 test-like), but the top 10 sites provide 80 %
  of the squared-error reduction.
- Cross-fitted global calibration of the blend: worse (+0.006 to +0.011). Disagreement-adaptive
  blending: no change (+0.0001 to +0.0005, 6-7 of 15 folds). Both rejected.
