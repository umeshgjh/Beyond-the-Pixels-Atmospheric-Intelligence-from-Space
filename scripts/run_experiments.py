"""E1-E3 tabular GBM experiments on the saved site-grouped folds, compared with the train-mean baseline.

    uv run python scripts/run_experiments.py            # all
    uv run python scripts/run_experiments.py E1 E3      # subset (baseline always re-run, it is free)

Writes per-experiment OOF/metrics via save_cv_result and auto-generated tables to
reports/cv/comparison_tables.md. The narrative report is reports/model_comparison.md.
"""

import sys
import time

import pandas as pd

from obscura.baselines import TrainMeanModel
from obscura.cv import (
    CV_REPORT_DIR,
    CVConfig,
    cross_validate,
    load_or_create_folds,
    save_cv_result,
)
from obscura.data import TARGETS, load_tables
from obscura.models import (
    LGBM_PARAMS,
    SITE_CONSTANT_FEATURES,
    XGB_PARAMS,
    check_features,
    lgbm_factory,
    xgb_factory,
)
from obscura.reporting import METRIC_COLS, md, paired_vs


def experiments(features):
    no_site_const = [f for f in features if f not in SITE_CONSTANT_FEATURES]
    return {
        "E1_lgbm_all": (lgbm_factory(features), features, LGBM_PARAMS),
        "E2_lgbm_no_site_const": (lgbm_factory(no_site_const), no_site_const, LGBM_PARAMS),
        "E3_xgb_all": (xgb_factory(features), features, XGB_PARAMS),
    }


def main() -> None:
    cfg = CVConfig.load()
    train, _, _, all_features = load_tables()
    check_features(all_features)
    folds = load_or_create_folds(train, cfg, create=False)  # must reuse the saved folds
    wanted = set(sys.argv[1:])

    base = cross_validate(TrainMeanModel, train, all_features, folds, cfg.seeds, name="train_mean")
    save_cv_result(base, cfg)
    results = {"train_mean": base}

    for name, (factory, feats, params) in experiments(all_features).items():
        if wanted and name.split("_")[0] not in wanted:
            continue
        t0 = time.time()
        res = cross_validate(factory, train, feats, folds, cfg.seeds, name=name, seeded_factory=True)
        save_cv_result(res, cfg, {"features": feats, "n_features": len(feats), "params": params,
                                  "runtime_s": round(time.time() - t0, 1)})
        results[name] = res
        print(f"{name}: {len(feats)} features, {time.time() - t0:.1f}s, "
              f"OOF MCRMSE {res.summary().loc['mcrmse', 'oof_mean']:.4f}")

    hashes = {r.folds_hash for r in results.values()}
    assert len(hashes) == 1, "experiments did not share folds"

    # ---- tables
    pd.set_option("display.width", 200, "display.precision", 4)
    pooled = pd.DataFrame({n: r.summary()["oof_mean"] for n, r in results.items()}).T[METRIC_COLS]
    pooled_sd = pd.DataFrame(
        {n: r.summary()["oof_std_over_seeds"] for n, r in results.items()}).T[METRIC_COLS]
    fold_mean = pd.DataFrame({n: r.summary()["fold_mean"] for n, r in results.items()}).T
    fold_sd = pd.DataFrame({n: r.summary()["fold_std"] for n, r in results.items()}).T
    per_seed = pd.concat(
        {n: r.repeat_metrics.set_index("seed")["mcrmse"] for n, r in results.items()}, axis=1).T

    lines = [f"# Auto-generated CV comparison (folds hash `{hashes.pop()}`)\n",
             "## Pooled OOF RMSE (mean over 3 seeds)\n", pooled.pipe(md),
             "\n## Pooled OOF RMSE, std over seeds\n", pooled_sd.pipe(md),
             "\n## Pooled OOF MCRMSE per seed\n", per_seed.pipe(md),
             "\n## Fold-level mean (15 folds)\n", fold_mean[METRIC_COLS].pipe(md),
             "\n## Fold-level std (15 folds)\n", fold_sd[METRIC_COLS].pipe(md)]
    for name, res in results.items():
        if name == "train_mean":
            continue
        lines += [f"\n## {name} vs train_mean (fold-paired, negative = better)\n",
                  paired_vs(res, base).pipe(md)]
    if "E2_lgbm_no_site_const" in results and "E1_lgbm_all" in results:
        lines += ["\n## E2 vs E1 (fold-paired, negative = E2 better)\n",
                  paired_vs(results["E2_lgbm_no_site_const"], results["E1_lgbm_all"]).pipe(md)]
    for name, res in results.items():
        if res.importance is None:
            continue
        imp = res.importance.drop(columns=["seed", "fold"]).groupby("feature").mean()
        top = {t: ", ".join(f"{f} ({v:.2f})" for f, v in imp[t].nlargest(5).items())
               for t in TARGETS}
        lines += [f"\n## {name}: top-5 gain share per target (avg over 15 fits)\n",
                  pd.Series(top, name="top features").to_frame().pipe(md)]
    out = CV_REPORT_DIR / "comparison_tables.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
