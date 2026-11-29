"""E8: train / resume / aggregate the 14-band CNN on the saved site-grouped folds.

Examples (on the GPU host, from the project root, with `src` importable):
    python scripts/run_e8_cnn.py --dry-run                 # tiny smoke run, separate run_root
    python scripts/run_e8_cnn.py --seeds 0 --folds 0       # one run (resumes automatically)
    python scripts/run_e8_cnn.py                           # all 3 seeds x 5 folds
    python scripts/run_e8_cnn.py --aggregate               # build OOF + metrics once all done

Interrupted runs resume from <run_root>/seed{s}_fold{k}/last.pt (config hash must match).
Writes only under outputs/models/E8_*/, outputs/oof/E8_*, reports/cv/E8_*.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import torch

from obscura.cv import CV_REPORT_DIR, CVConfig, load_or_create_folds, save_cv_result
from obscura.data import PROJECT_ROOT, load_tables
from obscura.reporting import METRIC_COLS
from obscura.vision.train import TrainConfig, aggregate, run_fold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "e8_cnn.yaml"))
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--no-resume", action="store_true", help="refuse to resume (fails if exists)")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="2 epochs, 192px, 1 fold, separate run_root; no OOF written")
    args = ap.parse_args()

    cv = CVConfig.load()
    train, *_ = load_tables()
    folds = load_or_create_folds(train, cv, create=False)
    over = {"num_workers": args.num_workers}
    if args.dry_run:
        over |= {"run_root": "outputs/models/E8_dryrun", "max_epochs": 2, "downsample": 2,
                 "experiment": "E8_dryrun", "norm_n_chips": 32, "tta": False}
    cfg = TrainConfig.from_yaml(Path(args.config), **over)
    seeds = args.seeds if args.seeds is not None else list(cv.seeds)
    fold_ids = args.folds if args.folds is not None else list(range(cv.n_splits))
    if args.dry_run:
        seeds, fold_ids = seeds[:1], fold_ids[:1]

    if args.aggregate:
        res, runs = aggregate(cfg, train, folds, seeds, cv.n_splits)
        tag = save_cv_result(res, cv, {"config": cfg.__dict__, "config_hash": cfg.hash()})
        runs.to_csv(CV_REPORT_DIR / f"{tag}_runs.csv", index=False)
        comp = {cfg.experiment: res.repeat_metrics[METRIC_COLS].mean()}
        for ref in ("E4_xgb_shrunk", "E7_selected_shrunk"):
            p = CV_REPORT_DIR / f"{ref}_cv{cv.version}_pooled_metrics.csv"
            if p.exists():
                comp[ref] = pd.read_csv(p)[METRIC_COLS].mean()
        comp = pd.DataFrame(comp).T
        comp.to_csv(CV_REPORT_DIR / f"{tag}_comparison.csv")
        print(comp.round(4).to_string())
        return

    print(f"config {cfg.hash()} device {args.device} torch {torch.__version__} "
          f"runs {[(s, k) for s in seeds for k in fold_ids]}", flush=True)
    for s in seeds:
        for k in fold_ids:
            summ = run_fold(cfg, train, folds, s, k, device=args.device,
                            resume=not args.no_resume, log=lambda m: print(m, flush=True))
            print(json.dumps({k2: summ[k2] for k2 in ("seed", "fold", "best_epoch",
                                                       "inner_holdout_mcrmse_best")
                              if k2 in summ}), flush=True)


if __name__ == "__main__":
    main()
