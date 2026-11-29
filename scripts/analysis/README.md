# Post-hoc analyses (read-only)

These scripts produced the final-stage analyses summarised in
[`reports/final_analyses.md`](../../reports/final_analyses.md). They read the saved out-of-fold
(OOF) predictions in `outputs/oof/`, the training/test features and the training labels, and print
their results. None of them trains a predictive model or uses test labels (which are not
available). Their logic is unchanged from the runs reported; only the location of the
intermediate weights file was changed to `outputs/analysis/` (git-ignored).

Run from the project root, after the experiments that produce the OOF files (E1-E9):

| Order | Script | Purpose | Needs |
|---|---|---|---|
| 1 | `adv.py` | Train-vs-test domain classifier (features only, no labels); writes density-ratio weights `outputs/analysis/w.parquet` | chip feature cache |
| 2 | `preds.py` | E7 test-vs-OOF prediction distributions; shift-weighted and "test-like sites" OOF comparison of E4/E6/E7 | `w.parquet`, final E7 submission |
| 3 | `resid.py` | Site-level structure of E7 residuals; can site bias be predicted from site features? | `w.parquet` |
| 4 | `calib.py` | Cross-fitted linear / residual calibration of E7 for `t_no2`, `t_co` (pre-registered acceptance rule) | `w.parquet` |
| 5 | `blend.py`, `blend_avg.py` | Fixed global E7-E9 blend weights (5-25 %), per-seed and seed-averaged | `w.parquet`, E9 OOF |
| 6 | `tsblend.py` | Target-specific E7-E9 weights with leave-one-seed-out and site-disjoint checks | `w.parquet` |
| 7 | `e1blend.py` | Adding E1 (LightGBM) to the 80:20 blend | `w.parquet`, E1 OOF |
| 8 | `iw.py` | Importance-weighting feasibility: AUC protocol, weight clipping/tempering, ESS, stability | chip feature cache |
| 9 | `temporal.py` | Month-of-year structure of targets and missingness (no year/date exists in the data) | - |
| 10 | `robust.py` | E7-E9 residual correlation, site-level consistency, cross-fitted calibration and adaptive blending | `w.parquet` |

`adv.py`, `iw.py` and `temporal.py` import XGBoost; none of these scripts imports torch.
