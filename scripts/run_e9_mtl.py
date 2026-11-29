"""E9: multi-task MLP on base + engineered chip features (site-grouped CV, resumable).

    uv run --with torch==2.11.0 python scripts/run_e9_mtl.py --pilot          # seed 0 fold 0
    uv run --with torch==2.11.0 python scripts/run_e9_mtl.py                  # 3 seeds x 5 folds
    uv run --with torch==2.11.0 python scripts/run_e9_mtl.py --aggregate      # OOF + vs E7/E4

Writes only outputs/models/E9_*/, and (aggregate) outputs/oof/E9_mtl_*, reports/cv/E9_mtl_*.
Does not import xgboost (on macOS torch and xgboost cannot share a process: OpenMP conflict).
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import torch

from obscura.chip_features import CACHE_PATH, feature_groups, load_or_extract
from obscura.cv import (
    CV_REPORT_DIR,
    OOF_DIR,
    CVConfig,
    CVResult,
    load_or_create_folds,
    save_cv_result,
)
from obscura.data import ID_COL, PROJECT_ROOT, load_tables
from obscura.mtl import MTLConfig, aggregate, run_fold
from obscura.reporting import METRIC_COLS, paired_vs

REFS = {"E7": "E7_selected_shrunk", "E4": "E4_xgb_shrunk"}


def build_inputs():
    train, test, _, base = load_tables()
    mtime = CACHE_PATH.stat().st_mtime_ns
    chip = load_or_extract(pd.concat([train[ID_COL], test[ID_COL]]).tolist())
    assert CACHE_PATH.stat().st_mtime_ns == mtime, "chip features were re-extracted"
    g = feature_groups([c for c in chip if c != ID_COL])
    chip_feats = list(dict.fromkeys(g["combined"] + g["combined_unmasked"]))
    data = train.merge(chip, on=ID_COL, how="left", validate="one_to_one")
    assert data[ID_COL].tolist() == train[ID_COL].tolist()
    return data, base + chip_feats


def load_saved(name, tag):
    return CVResult(name, "", pd.read_csv(CV_REPORT_DIR / f"{name}_{tag}_fold_metrics.csv"),
                    pd.read_csv(CV_REPORT_DIR / f"{name}_{tag}_pooled_metrics.csv"),
                    pd.read_parquet(OOF_DIR / f"{name}_{tag}_oof.parquet"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "e9_mtl.yaml"))
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pilot", action="store_true", help="seed 0 fold 0, separate run_root")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()

    cv = CVConfig.load()
    data, features = build_inputs()
    folds = load_or_create_folds(data, cv, create=False)
    over = {"experiment": "E9_pilot"} if args.pilot else {}
    cfg = MTLConfig.from_yaml(Path(args.config), **over)
    if args.pilot:  # one pilot folder per config, so pilots from older configs are kept, not reused
        cfg.run_root = f"outputs/models/E9_pilot_{cfg.hash()}"
    seeds = [0] if args.pilot else (args.seeds if args.seeds is not None else list(cv.seeds))
    fold_ids = [0] if args.pilot else (args.folds if args.folds is not None
                                       else list(range(cv.n_splits)))

    if args.aggregate:
        res, runs = aggregate(cfg, data, folds, seeds, cv.n_splits)
        tag = save_cv_result(res, cv, {"config": cfg.__dict__, "config_hash": cfg.hash(),
                                       "n_features": len(features), "features": features})
        runs.to_csv(CV_REPORT_DIR / f"{tag}_runs.csv", index=False)
        refs = {k: load_saved(v, f"cv{cv.version}") for k, v in REFS.items()}
        comp = pd.DataFrame({cfg.experiment: res.repeat_metrics[METRIC_COLS].mean(),
                             **{k: r.repeat_metrics[METRIC_COLS].mean() for k, r in refs.items()}}).T
        comp.to_csv(CV_REPORT_DIR / f"{tag}_comparison.csv")
        for k, r in refs.items():
            pv = paired_vs(res, r)
            pv.to_csv(CV_REPORT_DIR / f"{tag}_paired_vs_{k}.csv")
            print(f"\n{cfg.experiment} vs {k} (fold-paired, negative = E9 better)\n{pv}")
        print("\n", comp.round(4).to_string())
        return

    print(f"config {cfg.hash()} | {len(features)} features | device {args.device} | torch "
          f"{torch.__version__} | runs {[(s, k) for s in seeds for k in fold_ids]}", flush=True)
    for s in seeds:
        for k in fold_ids:
            t0 = time.time()
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            summ = run_fold(cfg, data, features, folds, s, k, device=args.device,
                            log=lambda m: print(m, flush=True))
            keep = ("seed", "fold", "best_epoch", "epochs_stage1", "refit_epochs",
                    "inner_holdout_mcrmse_best", "final_model_fitted_on", "n_outer_train",
                    "n_inputs", "n_parameters", "peak_gpu_mb", "seconds_this_session")
            print(json.dumps({k2: summ.get(k2) for k2 in keep if k2 in summ}
                             | {"wall_s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
