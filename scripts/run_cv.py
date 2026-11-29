"""Run site-grouped CV for a reference model and save OOF predictions + metrics.

Usage:
    uv run python scripts/run_cv.py --model train_mean
    uv run python scripts/run_cv.py --model zero
"""

import argparse

import pandas as pd

from obscura.baselines import ConstantModel, TrainMeanModel
from obscura.cv import CVConfig, cross_validate, load_or_create_folds, save_cv_result
from obscura.data import GROUP_COL, TARGETS, load_tables

MODELS = {
    "train_mean": TrainMeanModel,
    "zero": lambda: ConstantModel(0.0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="train_mean")
    args = ap.parse_args()

    cfg = CVConfig.load()
    train, _, _, features = load_tables()
    folds = load_or_create_folds(train, cfg)
    res = cross_validate(MODELS[args.model], train, features, folds, cfg.seeds, name=args.model)

    save_cv_result(res, cfg)
    summary = res.summary()

    pd.set_option("display.width", 160, "display.precision", 4)
    print(f"model={args.model}  folds={cfg.folds_path.name}  hash={res.folds_hash}  "
          f"{cfg.n_splits} folds x {len(cfg.seeds)} seeds, {train[GROUP_COL].nunique()} sites\n")
    fm = res.fold_metrics
    print(fm[["seed", "fold", "n_sites", "n_rows", *[f"n_{t}" for t in TARGETS],
              *[f"rmse_{t}" for t in TARGETS], "mcrmse"]].to_string(index=False))
    print("\n", summary.to_string())


if __name__ == "__main__":
    main()
