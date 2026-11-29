# Beyond the Pixels: Atmospheric Intelligence from Space

Our solution and research log for the **OBSCURA Satellite AI Research Challenge**: predicting five
atmospheric and fire-related quantities around industrial sites from Sentinel-2 image chips and
weather/terrain/surface features, with validation designed for **generalisation to unseen
facilities**.

The final submission is an **80 % / 20 % blend** of
- **E7**: per-target XGBoost with nested feature-set selection and nested shrinkage, and
- **E9**: a multi-task neural network with a shared encoder and five heads.

## Results at a glance

Site-grouped cross-validation (5 folds x 3 seeds, identical folds for every model; masked MCRMSE,
lower is better). Values are pooled out-of-fold scores averaged over the three seeds.

| Model | t_ch4 | t_no2 | t_co | t_aai | t_firms | **MCRMSE** | Source |
|---|---|---|---|---|---|---|---|
| Train-mean baseline | 1.0117 | 1.0052 | 1.0046 | 1.0100 | 1.0168 | 1.0097 | local |
| E1 LightGBM (29 features) | 1.0497 | 0.9399 | 1.0255 | 0.6300 | 1.0692 | 0.9429 | local |
| E3 XGBoost (29 features) | 1.0498 | 0.9319 | 1.0152 | 0.6284 | 1.0691 | 0.9389 | local |
| E4 XGBoost + nested shrinkage | 1.0103 | 0.9300 | 0.9960 | 0.6286 | 1.0125 | 0.9155 | local |
| E6 + combined SWIR chip features | 1.0055 | 0.9488 | 0.9943 | 0.6227 | 0.8642 | 0.8871 | local |
| **E7** per-target feature-set selection | 1.0044 | 0.9390 | 0.9914 | 0.6193 | 0.8627 | **0.8834** | local |
| E8 14-band CNN (from scratch) | | | | | | 0.9408 | **reported from the GPU-cluster run; not reproduced locally** |
| E9 multi-task MLP | 1.0543 | 0.9658 | 1.0035 | 0.6661 | 0.9158 | 0.9211 | local |
| **Final: 0.8 x E7 + 0.2 x E9** | 1.0026 | 0.9274 | 0.9863 | 0.6139 | 0.8586 | **0.8778** | local (`scripts/analysis/blend.py`) |

Kaggle **public** leaderboard (about 17 % of the test set; scores as reported by the team, not
re-computable here):

| Submission | Public score |
|---|---|
| E7 three-seed ensemble | 1.12556 |
| 0.8 x E7 + 0.2 x E9 | **1.12454** |

The large gap between CV (about 0.88) and the leaderboard (about 1.12) is discussed under
[Limitations](#limitations).

## Contents

- [Task and data](#task-and-data)
- [Validation methodology](#validation-methodology)
- [Features](#features)
- [Experiments](#experiments)
- [Final pipeline](#final-pipeline)
- [Installation](#installation)
- [Reproducing the results](#reproducing-the-results)
- [Reproducibility notes](#reproducibility-notes)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Data and attribution](#data-and-attribution)
- [Competition rules](#competition-rules)
- [License](#license)

## Task and data

For each anonymised site-window, predict five targets, all released as z-scores computed with
unpublished training-set statistics:

| Target | Meaning |
|---|---|
| `t_ch4` | XCH4 enhancement (site minus regional background), Sentinel-5P |
| `t_no2` | Tropospheric NO2 enhancement, Sentinel-5P |
| `t_co` | CO enhancement, Sentinel-5P |
| `t_aai` | Absorbing aerosol index |
| `t_firms` | Fire/flare thermal-anomaly intensity (FIRMS); 82.6 % of rows sit at one floor value, -0.439 |

- **Training:** 3,218 rows from 81 sites. **Test:** 1,221 rows from different facilities and a
  later, non-overlapping time period.
- **Missing labels:** `t_ch4` 65.4 %, `t_no2` 2.7 %, `t_co` 0.9 %. Missing labels are not scored.
- **Inputs:** a 384 x 384 x 14 `uint16` Sentinel-2 chip per row (B1-B12 surface reflectance x 1e-4,
  scene classification SCL, cloud probability CLDPRB), plus 29 numerical features (weather,
  terrain, month-of-year, cloud fraction, spectral indices).
- **Metric:** masked mean column-wise RMSE: RMSE per target over labelled rows only, averaged over
  the five targets.
- **Rules followed:** no external data; no attempt to identify sites, locations or dates.

The data is **not included** in this repository. Place the official competition files as:

```text
data/obscura/
├── train.csv
├── test.csv
├── sample_submission.csv
└── images/<sample_id>.tif      # 4,439 chips (about 8.6 GB)
```

Key data findings are in [`reports/dataset_inspection.md`](reports/dataset_inspection.md) and
[`reports/eda_summary.md`](reports/eda_summary.md).

## Validation methodology

Site identity explains 32-64 % of target variance, and chips from the same site are near-identical,
so **random K-fold would massively overstate performance**. Everything here uses site-grouped
validation:

- **Outer CV:** `GroupKFold(n_splits=5, shuffle=True)` on `site_key`, repeated for seeds 0, 1, 2
  ([`configs/cv.yaml`](configs/cv.yaml)). The assignment is generated once
  (`data/processed/folds_v1.csv`, git-ignored because it contains competition identifiers) and
  reused by every model. It is regenerated deterministically by `scripts/run_cv.py`; its content
  hash is logged as `23886db1ec86`.
- **Nested inner validation:** every data-dependent choice (shrinkage strength, feature set,
  early-stopping epoch, preprocessing statistics) is made on site-grouped inner folds inside each
  outer training partition. Outer validation labels are used only for final scoring. Tests corrupt
  outer-fold labels and assert that the fold's selections and predictions are bit-identical.
- **Masked metrics:** each target is scored only on its labelled rows (`src/obscura/metrics.py`).
- **Reporting:** pooled OOF MCRMSE averaged over seeds, per-target RMSE, per-seed scores and
  fold-paired comparisons on identical rows. Late-stage decisions used acceptance rules fixed
  before seeing results.

## Features

1. **Base (29 numerical features)** from `train.csv` / `test.csv`. `elevation` and `slope` are
   constant within each site.
2. **SWIR chip features** (`src/obscura/chip_features.py`; 93 extracted, cached in
   `data/processed/chip_features_v1.parquet`):
   - B11/B12 distribution statistics: mean, std, min, max, p90/p95/p99, IQR, skew, and B12/B11
     ratio percentiles;
   - bright-pixel statistics: fractions above fixed reflectance thresholds, within-chip robust-z
     outliers, near-saturation counts, and "SWIR-anomaly" candidates (B12 >= 0.8 and
     B12/B11 >= 1.2);
   - spatial statistics: connected bright regions, their sizes, centroid distance, dispersion and
     central-window share.

   Each statistic is computed on cloud-masked (CLDPRB < 40, SCL not 0/3/8/9/10) and on all valid
   pixels. All thresholds were fixed from sensor properties and the unlabelled pixel distribution,
   not tuned on targets. These are **reflectance** statistics, not temperature measurements. The
   masked B11/B12 means reproduce the dataset's own `b11_mean`/`b12_mean` (r = 0.9998).
   Quality report: [`reports/e6_chip_feature_quality.md`](reports/e6_chip_feature_quality.md).
3. **Model inputs per candidate set** (used by E7):

   | Set | Features |
   |---|---|
   | F0 | 29 base features |
   | F1 | + B11/B12 distribution statistics (masked) |
   | F2 | + bright-pixel statistics (masked) |
   | F3 | + spatial statistics |
   | F4 | + all masked SWIR statistics |
   | F5 | + all unmasked SWIR statistics |

## Experiments

Detailed write-ups are in `reports/`.

| ID | What | Outcome | Report |
|---|---|---|---|
| E1-E3 | LightGBM / XGBoost per target on the 29 base features; with and without site-constant features | Beat the train mean, but almost only through `t_aai` (plus `t_no2`); `t_ch4`, `t_co`, `t_firms` worse than the mean; removing `elevation`/`slope` made no difference | [model_comparison.md](reports/model_comparison.md) |
| E4 | Per-target shrinkage toward the training mean, alpha chosen by nested site-grouped CV | 0.9389 -> **0.9155**; weak targets pulled back to the mean, strong targets untouched; 13 of 15 folds better | [model_comparison_e4.md](reports/model_comparison_e4.md) |
| E5 | Hurdle model for `t_firms` (detection classifier x conditional intensity) | No improvement over E4 (1.0144 vs 1.0125); the classifier has little transferable signal | [model_comparison_e5.md](reports/model_comparison_e5.md) |
| E6 | SWIR chip features (distribution / bright / spatial / combined / unmasked) | `t_firms` 1.0125 -> 0.86; MCRMSE 0.9155 -> 0.884-0.887, gain driven by a few persistently active facilities | [model_comparison_e6.md](reports/model_comparison_e6.md) |
| E7 | Per-target choice among F0-F5 by nested inner CV, with E4 shrinkage | **0.8834**; best single model; about level with E6-unmasked at higher cost | [model_comparison_e7.md](reports/model_comparison_e7.md) |
| E8 | 26-input-channel CNN from scratch (all 14 bands; SCL one-hot), inner-holdout early stopping, run on an NVIDIA A40 | 0.9408 (reported from the cluster run) | [e8_design.md](reports/e8_design.md) |
| E9 | Multi-task MLP (shared encoder, 5 heads, masked target-balanced loss), two-stage: inner early stopping then refit on the full outer-training partition | 0.9211; weaker alone, useful in a blend | `reports/cv/E9_mtl_cv1_*` |
| Blend | Fixed global E7-E9 weights | 20 % E9: 0.8778, better on all seeds and 13 of 15 folds | [final_analyses.md](reports/final_analyses.md) |
| Post-hoc | Calibration, target-specific weights, adding E1, importance weighting, temporal analysis, adaptive blending | All rejected under pre-registered acceptance rules | [final_analyses.md](reports/final_analyses.md) |

## Final pipeline

1. **Final E7** ([`scripts/train_final_e7.py`](scripts/train_final_e7.py),
   [`src/obscura/final.py`](src/obscura/final.py)): E7's per-fold procedure applied to all 3,218
   labelled rows, for seeds 0, 1 and 2.
   - For each candidate set F0-F5: inner site-grouped CV, per-target shrinkage alpha, and a refit
     on all rows.
   - For each target: the set with the lowest inner error.
   - The three seeds' test predictions are averaged.
   - A test shows that, given an E7 training fold, this code reproduces E7's selections and
     predictions exactly.

   Selected sets in the final run: `t_ch4` F1, `t_no2` F0/F3/F3, `t_co` F3, `t_aai` F5,
   `t_firms` F5.
2. **Final E9** ([`scripts/train_final_e9_blend.py`](scripts/train_final_e9_blend.py),
   [`src/obscura/final_mtl.py`](src/obscura/final_mtl.py)): for each seed, early stopping on an
   inner site-grouped holdout, then preprocessing, target scaler and a fresh model refitted on all
   3,218 rows for best epoch + 1 epochs (18 / 12 / 7 epochs for seeds 0 / 1 / 2). The three seeds
   are averaged. A test shows that, given an E9 training fold, this code reproduces E9's outer-fold
   predictions bit for bit.
3. **Blend:** exactly `0.8 x E7 + 0.2 x E9`, aligned by `sample_id`. The weight was fixed from the
   OOF analysis before test predictions existed.

Both final scripts:
- validate the submission against `sample_submission.csv` (row count, columns, order, `sample_id`
  order, duplicates, finite values, CSV round-trip);
- write it through a temporary file that is renamed into place only after all checks pass;
- verify that protected files are unchanged;
- write a `manifest.json` last, with configuration, seeds, epochs and SHA-256 hashes of data,
  code, models and outputs.

## Installation

Requires Python 3.11 (pinned in `.python-version`); all results were produced with Python 3.11.
`requirements.txt` contains no torch; `requirements-vision.txt` adds exactly `torch==2.11.0` on top
of it, so the two never conflict. The commands below were tested in fresh virtual environments
(dependency check clean; tabular and neural-network test subsets passing).

**Option A: uv (recommended; exact versions from `uv.lock`)**

```bash
uv sync --extra dev                                   # core + pytest/ruff, installs the package
uv run --with torch==2.11.0 python <script>.py        # neural-network scripts (E8, E9, final blend)
```

Do not use `uv sync --extra vision`: that optional extra pins torch 2.15.0, which was never used
for any result.

**Option B: pip**

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # tabular pipeline + tests
pip install -r requirements-vision.txt       # optional: adds torch 2.11.0 (CPU wheel)
pip install -e . --no-deps                   # makes `import obscura` work for all scripts
```

For a CUDA GPU, install the torch 2.11.0 build matching your CUDA version from the PyTorch package
index instead of the default wheel (E8 used 2.11.0+cu128).

## Reproducing the results

Run from the repository root with the data in place. Runtimes are on an Apple-silicon laptop
unless stated.

```bash
uv run python notebooks/01_eda.py                       # EDA figures and caches (optional)
uv run python scripts/run_cv.py --model train_mean      # creates data/processed/folds_v1.csv
uv run python scripts/run_experiments.py                # E1-E3 (about 1 min)
uv run python scripts/run_e4_shrinkage.py               # E4 (about 2 min)
uv run python scripts/run_e5_hurdle.py                  # E5 (about 1 min)
uv run python scripts/extract_chip_features.py          # chip features, all 4,439 chips (about 1 min)
uv run python scripts/run_e6_chip_features.py           # E6 (about 11 min)
uv run python scripts/e6_robustness.py
uv run python scripts/run_e7_target_selection.py        # E7 (about 13 min)
uv run --with torch==2.11.0 python scripts/run_e9_mtl.py              # E9, 15 runs (about 1 min, CPU)
uv run --with torch==2.11.0 python scripts/run_e9_mtl.py --aggregate
```

Final submission:

```bash
uv run python scripts/train_final_e7.py                                   # about 2.5 min
uv run --with torch==2.11.0 python scripts/train_final_e9_blend.py        # seconds; needs E9 CV first
# -> outputs/submissions/e7e9_blend80_20_seeds0-1-2.csv
```

E8 (GPU). See [`reports/e8_design.md`](reports/e8_design.md):

```bash
python scripts/check_e8_env.py --write
python scripts/run_e8_cnn.py --dry-run
E8_ENV_DIR=/path/to/conda/envs/<env-name> sbatch scripts/submit_e8.slurm   # SLURM example
python scripts/run_e8_cnn.py --aggregate
```

Post-hoc analyses: see [`scripts/analysis/README.md`](scripts/analysis/README.md) (run `adv.py`
first).

Tests:

```bash
uv run pytest -q                                                   # tabular tests
uv run --with torch==2.11.0 pytest tests/test_vision.py tests/test_mtl.py tests/test_final_mtl.py
```

On macOS, torch's bundled OpenMP runtime cannot share a process with XGBoost/LightGBM, which
segfault or deadlock. `tests/conftest.py` therefore leaves the torch test modules out of mixed
runs on macOS and prints how to run them separately. Linux is unaffected.

## Reproducibility notes

What was verified, and how:
- **Repeat runs:** E4, E5, E6 and E7 were each run twice; all their prediction and metric files
  were byte-identical. E1 and E3 reruns reproduced their OOF predictions exactly. The chip feature
  extraction re-extracts bit-identically.
- **Final pipelines:** each saved model is reloaded and must reproduce its test predictions
  exactly before a submission is written. The final E7 and final E9-blend pipelines were each run
  once to produce the submissions.
- **Resume:** for E8 and E9 (CPU, tests), an interrupted and resumed run gives bit-identical
  weights and predictions to an uninterrupted run.
- **Not verified:** CUDA/bf16 runs may differ slightly between runs despite deterministic
  settings.
- **Seeds:** fixed everywhere (fold assignment, inner folds, model seeds, augmentation).
- **Tests:** `tests/` covers masking, fold isolation, leakage (corrupted outer labels),
  determinism, checkpoint resume and submission validation.

## Limitations

- **Site and time shift dominate the test error.** CV MCRMSE is about 0.88 but the public
  leaderboard is about 1.12.
  - Test facilities differ from training ones in their features: higher and barer terrain
    (`elevation` Kolmogorov-Smirnov statistic 0.34; 29 % of test rows at 0 m elevation vs 56 % of
    training rows; bare-soil share of chip pixels 73 % vs 67 %).
  - We do not quote a train-vs-test classifier AUC as a measure of shift. Test rows have no site
    identifier (and inferring one is not allowed), so such a classifier cannot be validated with
    test sites kept apart; its AUC is inflated by within-test-site similarity
    ([details](reports/final_analyses.md#1-where-the-cv-to-leaderboard-gap-comes-from-advpy-predspy-residpy)).
  - The excess error is concentrated in `t_no2` and `t_co`, where test-like training sites have
    site-level offsets that the features cannot predict.
  - Test data also comes from a later period, and the data has **no year or date** (only
    month-of-year), so temporal drift cannot be validated.
  - Calibration, importance weighting and temporal validation were investigated and rejected
    ([final_analyses.md](reports/final_analyses.md)).
- **Gains are concentrated.** The `t_firms` improvement from chip features, and the blend's gain
  over E7, rest largely on a small number of sites.
- **Leaderboard noise.** The public leaderboard uses about 17 % of the test set; the 0.001
  difference between E7 and the blend is within noise.
- **E8 not reproduced locally.** E8 was trained on a GPU cluster; its outputs are not in this
  repository.
- **Restricted inputs not included.** Data, derived features, OOF predictions, models and
  submissions are git-ignored, so results must be regenerated from the official data.

## Repository layout

```text
src/obscura/          library: data, cv, metrics, models, shrinkage, hurdle, chip_features,
                      selection, final (E7), mtl + final_mtl (E9), vision/ (E8 CNN)
scripts/              experiment runners (run_*.py), final pipelines (train_final_*.py),
                      chip feature extraction, SLURM job, analysis/ (post-hoc studies)
configs/              cv.yaml (folds), e8_cnn.yaml, e9_mtl.yaml
notebooks/            01_eda.py / 01_eda.ipynb
reports/              write-ups, figures, cv/ (per-experiment metric tables)
tests/                pytest suite
data/, outputs/       created locally; contents git-ignored
```

## Data and attribution

The OBSCURA competition data is not redistributed here and is not covered by this repository's
license. As stated in the competition's data description, it contains modified Copernicus
Sentinel data (Sentinel-2, Sentinel-5P, 2022-2026, processed by ESA); FIRMS (NASA); ERA5-Land
(C3S/ECMWF); and Copernicus DEM GLO-30 (ESA), accessed via Google Earth Engine.

This repository contains **no** competition data files, satellite imagery, derived feature
tables, out-of-fold or test predictions, submission files, sample identifiers or site
identifiers. All of these are produced locally and are git-ignored. Figures show only aggregate
statistics.

## Competition rules

- Kaggle: public code sharing is permitted, but it must also be made available to all
  participants through the competition's Kaggle discussion forum or a Kaggle notebook. Post a link
  to this repository there when it is made public.
- Devpost: references to a GitHub repository are permitted.

## License

The [MIT license](LICENSE) applies **only to the original source code and documentation in this
repository**. It does not cover the OBSCURA competition data, the Sentinel-2/Sentinel-5P, FIRMS,
ERA5-Land or Copernicus DEM data it derives from, or any other third-party material, which remain
under their own terms.
