# E8 design: 14-band CNN baseline (implemented and tested; NOT yet trained)

*2026-11-28. Code: `src/obscura/vision/`, `scripts/run_e8_cnn.py`, `scripts/check_e8_env.py`, `configs/e8_cnn.yaml`. Tests: `tests/test_vision.py` (18) + `tests/conftest.py`.*

## Data flow

1. **Rows:** from `train.csv`.
2. **Outer split:** `folds_v1.csv` via `iter_splits`. This is the same split as E1–E7: 3 seeds × 5 folds, hash `23886db1ec86`.
3. **Inner holdout:** inside the outer training partition, inner fold 0 of the E4 rule (`GroupKFold(5)`, `random_state = 1000·seed + fold`) becomes the **site-grouped early-stopping holdout**, about 20% of the training sites. The other 80% (inner-train) is used for fitting. The code asserts that inner-train, holdout and outer-val share no sites and no samples.
4. **Fold-local preprocessing**, fitted on inner-train only:
   - per-band reflectance mean/std from 256 chips × 4,096 valid pixels, deterministic;
   - per-target mean/std over labelled rows.
5. **Images:** each item decodes `images/<sample_id>.tif` on demand. Every id is checked to exist up front. Nothing is cached in RAM; DataLoader workers decode in parallel.
6. **Input tensor:** 26 channels, built from all 14 source channels with none dropped:

   | Channels | Content |
   |---|---|
   | 12 | Reflectance: DN × 1e-4, clipped to [0, 2], standardised; nodata pixels set to 0 |
   | 1 | CLDPRB / 100 |
   | 1 | Valid mask |
   | 12 | SCL one-hot (SCL is categorical, so it is never fed in as a number) |

7. **Augmentation:** the 8 flips and rotations of the square, a pure function of (seed, epoch, row), so it doesn't depend on worker count or on resuming.
8. **Model:** `ChipCNN`, a from-scratch ResNet-style network.
   - Stem 32 channels, stride 2, then stages of 32 / 64 / 128 / 256 channels with 2 BasicBlocks each.
   - Global **mean and max** pooling are concatenated, so small, intense features aren't averaged away; then dropout 0.3 and a 5-output linear layer.
   - 2.81 M parameters. No ImageNet weights, which would force discarding or remapping 11 of the 14 bands.
9. **Loss:** masked MSE. Each target is averaged over its own labelled rows in the batch, then targets are averaged, matching how MCRMSE weights them.
10. **Optimisation:** AdamW (lr 1e-3, weight decay 0.01), 1 warm-up epoch then cosine decay, bf16 autocast on CUDA, gradient clipping at 1.0, at most 40 epochs, patience 8 on the **inner-holdout** MCRMSE.
11. **Outputs:** best-epoch weights produce 8-way TTA predictions for the outer validation fold (and for the holdout, saved for future post-hoc work). `--aggregate` assembles the 15 runs into OOF predictions using the same `assemble_cv_result` / `save_cv_result` pipeline as E1–E7, after checking each run's predicted ids exactly equal its fold's validation ids.

## Files per run: `outputs/models/E8_cnn14/seed{s}_fold{k}/`

| File | Contents |
|---|---|
| `last.pt` | Full state: model, optimiser, scheduler, epoch, best, patience counter, history, Python/NumPy/torch/CUDA RNG, config hash |
| `best.pt` | Best weights, chosen on the inner holdout |
| `norm_stats.json` | Fold-local normalisation statistics |
| `log.csv` | Per-epoch log, rewritten from history so a resume never duplicates rows |
| `preds_val.parquet`, `preds_holdout.parquet` | Predictions |
| `done.json` | Run summary |

- All writes are atomic: temporary file, fsync, then `os.replace`.
- A rerun resumes from `last.pt` or returns immediately if `done.json` exists.
- A changed config, by result-relevant hash, refuses to resume. `num_workers` and paths are excluded from the hash.

Aggregated outputs: `outputs/oof/E8_cnn14_cv1_oof.parquet` and `reports/cv/E8_cnn14_cv1_{fold_metrics,pooled_metrics,summary,runs,comparison}.csv`, with E4 and E7 shown alongside for comparison.

## Resource estimate (A40, full 384 px)

| Item | Estimate | Basis |
|---|---|---|
| Compute | 33 GFLOP per image (forward + backward); 8.3 at 192 px | `torch.utils.flop_counter` |
| GPU time per epoch | ~2–4 s for ~2,050 training images | at an assumed 20–40 TFLOPS effective bf16 |
| Data loading per epoch | ~10–20 s with 8 workers, likely the bottleneck | 9.8 ms/chip decode measured on the Mac, plus preprocessing |
| Per run | ≤ 40 epochs, probably 15–25 with early stopping: about 3–10 min | |
| All 15 runs | ~1–2.5 h | |
| VRAM | expected well under 10 GB at batch 32 | `check_e8_env.py` measures peak VRAM before training |
| Host RAM | ~8 GB of loader prefetch buffers (8 workers × 2 batches × 490 MB float32); ~2 GB at `downsample: 2` | |
| Host→GPU traffic | ~39 GB per epoch at full resolution | |
| Disk | ~45 MB per run, ~0.7 GB total | |

## Problems found

1. **Torch versions differ.** `uv.lock` pins torch 2.15.0 / torchvision 0.29.2; NTU has 2.11.0 / 0.26.0. **Do not run `uv sync` on NTU.**
   - Use NTU's environment. `run_e8_cnn.py` adds `src/` to the path itself; `pip install -e . --no-deps` also works.
   - The code avoids newer APIs and was tested on torch 2.11.0, CPU only, in a throwaway `uv --with` environment. The project venv and lock are unchanged.
2. **NTU must also have** numpy, pandas, pyarrow, scikit-learn, scipy and pyyaml. The listed environment names only torch, timm and the TIFF libraries. `check_e8_env.py` verifies these, plus the folds hash, image coverage, CUDA/bf16, decode speed and peak VRAM.
3. **macOS-only OpenMP conflict:** torch's bundled `libomp` and Homebrew's `libomp` (used by xgboost/lightgbm) segfault or deadlock in one process. `tests/conftest.py` keeps the vision tests out of mixed runs on macOS with a visible warning. On Linux nothing is excluded.
4. **GPU code paths are untested** (bf16 autocast, CUDA determinism). Resume was verified bit-for-bit on CPU. On GPU, `use_deterministic_algorithms(warn_only=True)` plus bf16 may still give tiny run-to-run differences. The pooling layer is written to avoid the non-deterministic CUDA adaptive-max-pool backward.
5. **Scientific risks:**
   - **Chips are site fingerprints:** 92.7% of nearest neighbours come from the same site, so a CNN can memorise sites. Site-grouped early stopping limits but can't remove this.
   - **Noisy early stopping:** the holdout is about 13 sites, so best-epoch choice will vary.
   - **Less training data:** the 20% holdout is never trained on, which is the price of honest early stopping.
   - **Varying pixel scale:** each frame is cropped to its facility, so ground scale differs between sites, and flips/rotations don't address that.
   - **Comparison targets:** E4 = 0.9155, E7 = 0.8834 MCRMSE.

## Run order on NTU (once approved)

```bash
python scripts/check_e8_env.py --write
python -m pytest tests/test_vision.py -q
python scripts/run_e8_cnn.py --dry-run            # 2 epochs, 192 px, seed 0 fold 0, separate run_root
python scripts/run_e8_cnn.py                      # 15 runs; safe to interrupt and rerun
python scripts/run_e8_cnn.py --aggregate
```
