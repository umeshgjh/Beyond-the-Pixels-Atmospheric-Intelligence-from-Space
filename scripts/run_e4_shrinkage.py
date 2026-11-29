"""E4: E3 XGBoost + per-target shrinkage toward the training-fold mean, alpha chosen by nested
site-grouped CV inside each outer training partition.

    uv run python scripts/run_e4_shrinkage.py

Reads (never writes) the E1-E3 outputs; verifies they are unchanged and that E4's raw
predictions reproduce E3 exactly. Writes E4_* files, figures and reports/cv/E4_tables.md.
"""

import hashlib
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from obscura.baselines import TrainMeanModel
from obscura.cv import (
    CV_REPORT_DIR,
    OOF_DIR,
    CVConfig,
    cross_validate,
    load_or_create_folds,
    save_cv_result,
)
from obscura.data import FIG_DIR, ID_COL, PROCESSED_DIR, TARGETS, load_tables
from obscura.models import XGB_PARAMS, xgb_factory
from obscura.reporting import METRIC_COLS, md, paired_vs
from obscura.shrinkage import (
    ALPHA_GRID,
    N_INNER,
    inner_seed,
    nested_shrinkage_cv,
    shrink,
)

# Validated categorical slots 1-2 (reference palette, light mode) + neutral reference gray.
C_BASE, C_RAW, C_SHR = "#9a9893", "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
PROTECTED = ["E1_lgbm_all", "E2_lgbm_no_site_const", "E3_xgb_all"]


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_hashes() -> dict:
    files = [p for n in PROTECTED for p in sorted([*OOF_DIR.glob(f"{n}_cv*"),
                                                   *CV_REPORT_DIR.glob(f"{n}_cv*")])]
    return {str(p.name): sha(p) for p in files}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_rmse(pooled: pd.DataFrame, out):
    cols = [f"rmse_{t}" for t in TARGETS] + ["mcrmse"]
    labels = TARGETS + ["MCRMSE"]
    x = np.arange(len(cols))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for i, (name, c, lab) in enumerate([("train_mean", C_BASE, "Train-mean baseline"),
                                        ("E4_xgb_raw", C_RAW, "XGBoost raw (= E3)"),
                                        ("E4_xgb_shrunk", C_SHR, "XGBoost shrunk (E4)")]):
        v = pooled.loc[name, cols].to_numpy(float)
        ax.bar(x + (i - 1) * w, v, w - 0.03, color=c, label=lab)
    for j, col in enumerate(cols):  # label only the E4 bar
        v = pooled.loc["E4_xgb_shrunk", col]
        ax.text(x[j] + w, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xticks(x, labels, color=INK)
    ax.set_ylim(0.5, 1.15)
    ax.set_ylabel("Pooled OOF RMSE (mean of 3 seeds)", color=INK2, fontsize=9)
    ax.set_title("Per-target RMSE before and after shrinkage (lower is better)",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_alphas(alphas: pd.DataFrame, out):
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(11, 3.4), dpi=150, sharey=True)
    edges = np.append(ALPHA_GRID - 0.025, 1.025)
    for ax, t in zip(axes, TARGETS):
        a = alphas.query("target == @t")["alpha"]
        ax.hist(a, bins=edges, color=C_SHR, rwidth=0.85)
        ax.axvline(a.median(), color=INK, lw=1)
        ax.set_title(f"{t}\nmedian {a.median():.2f}, IQR {a.quantile(.25):.2f}–{a.quantile(.75):.2f}",
                     fontsize=9, color=INK)
        ax.set_xlim(-0.05, 1.05)
        ax.set_xticks([0, 0.5, 1])
        style(ax)
    axes[0].set_ylabel("count of (seed, outer fold)\nof 15", color=INK2, fontsize=9)
    fig.suptitle("Selected alpha per target (inner site-grouped CV; 0 = train mean, 1 = raw model)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_folds(base, raw, shr, out):
    key = ["seed", "fold"]
    m = (base.fold_metrics[key + ["mcrmse"]].rename(columns={"mcrmse": "base"})
         .merge(raw.fold_metrics[key + ["mcrmse"]].rename(columns={"mcrmse": "raw"}), on=key)
         .merge(shr.fold_metrics[key + ["mcrmse"]].rename(columns={"mcrmse": "shr"}), on=key))
    m = m.sort_values("base").reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150,
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(m))
    for i in y:
        ax1.plot([m.raw[i], m.shr[i]], [i, i], color=GRID, lw=2, zorder=1)
    ax1.scatter(m.base, y, s=36, color=C_BASE, label="Train-mean", zorder=2,
                edgecolor="white", lw=1.5)
    ax1.scatter(m.raw, y, s=36, color=C_RAW, label="XGB raw (E3)", zorder=3,
                edgecolor="white", lw=1.5)
    ax1.scatter(m.shr, y, s=36, color=C_SHR, label="XGB shrunk (E4)", zorder=4,
                edgecolor="white", lw=1.5)
    ax1.set_yticks(y, [f"s{s} f{f}" for s, f in zip(m.seed, m.fold)], fontsize=8)
    ax1.set_xlabel("Outer-fold MCRMSE", color=INK2, fontsize=9)
    ax1.set_title("Outer-fold MCRMSE (folds sorted by baseline)", fontsize=10, color=INK, loc="left")
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax1)
    ax1.xaxis.grid(True, color=GRID, lw=0.8)
    ax1.yaxis.grid(False)
    d = (m.shr - m.raw).to_numpy()
    order = np.argsort(d)
    ax2.barh(np.arange(len(d)), d[order], color=[C_SHR if v < 0 else C_RAW for v in d[order]],
             height=0.7)
    ax2.axvline(0, color=INK2, lw=0.8)
    ax2.set_yticks(np.arange(len(d)),
                   [f"s{m.seed[i]} f{m.fold[i]}" for i in order], fontsize=8)
    ax2.set_xlabel("E4 − E3 MCRMSE (negative = shrinkage helps)", color=INK2, fontsize=9)
    ax2.set_title(f"Shrinkage helps in {(d < 0).sum()}/{len(d)} folds",
                  fontsize=10, color=INK, loc="left")
    style(ax2)
    ax2.xaxis.grid(True, color=GRID, lw=0.8)
    ax2.yaxis.grid(False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    cfg = CVConfig.load()
    train, _, _, features = load_tables()
    folds = load_or_create_folds(train, cfg, create=False)
    before = protected_hashes()
    assert len(before) >= 15, f"expected E1-E3 outputs, found {len(before)} files"

    t0 = time.time()
    res = nested_shrinkage_cv(xgb_factory(features), train, features, folds, cfg.seeds,
                              name="E4_xgb")
    runtime = time.time() - t0
    base = cross_validate(TrainMeanModel, train, features, folds, cfg.seeds, name="train_mean")

    # --- E4 raw must reproduce the saved E3 predictions exactly (same model, data, seed)
    e3 = pd.read_parquet(OOF_DIR / f"E3_xgb_all_cv{cfg.version}_oof.parquet")
    if not e3.equals(res.raw.oof):
        raise AssertionError("E4 raw predictions differ from saved E3 OOF")
    assert {base.folds_hash, res.raw.folds_hash, res.shrunk.folds_hash} == {res.raw.folds_hash}

    # --- save
    meta = {"features": features, "params": XGB_PARAMS, "alpha_grid": ALPHA_GRID.tolist(),
            "n_inner": N_INNER, "inner_seed_rule": "1000*seed + outer_fold",
            "runtime_s": round(runtime, 1)}
    save_cv_result(res.raw, cfg, meta)
    save_cv_result(res.shrunk, cfg, meta)
    tag = f"cv{cfg.version}"
    combo = res.raw.oof.merge(res.shrunk.oof, on=[ID_COL, "seed", "fold"],
                              suffixes=("_raw", "_shrunk"))
    al_wide = res.alphas.pivot_table(index=["seed", "fold"], columns="target",
                                     values="alpha")[TARGETS]
    al_wide.columns = [f"alpha_{t}" for t in al_wide.columns]
    combo = combo.merge(al_wide.reset_index(), on=["seed", "fold"])
    combo.to_parquet(OOF_DIR / f"E4_xgb_raw_and_shrunk_{tag}_oof.parquet", index=False)
    res.alphas.to_csv(CV_REPORT_DIR / f"E4_alphas_{tag}.csv", index=False)
    res.curves.to_csv(CV_REPORT_DIR / f"E4_inner_alpha_curves_{tag}.csv", index=False)
    res.inner_folds.to_csv(PROCESSED_DIR / f"E4_inner_folds_{tag}.csv", index=False)

    stab = res.alphas.groupby("target")["alpha"].agg(
        mean="mean", std=lambda a: a.std(ddof=0), min="min",
        q25=lambda a: a.quantile(0.25), median="median", q75=lambda a: a.quantile(0.75),
        max="max", n_alpha_0=lambda a: int((a == 0).sum()), n_alpha_1=lambda a: int((a == 1).sum()),
    ).loc[TARGETS]
    seed_stab = res.alphas.pivot_table(index="target", columns="seed", values="alpha",
                                       aggfunc="mean").loc[TARGETS]
    seed_stab.columns = [f"mean_seed{c}" for c in seed_stab.columns]
    stab = stab.join(seed_stab)
    stab.to_csv(CV_REPORT_DIR / f"E4_alpha_stability_{tag}.csv")

    # --- tables
    results = {"train_mean": base, "E4_xgb_raw": res.raw, "E4_xgb_shrunk": res.shrunk}
    pooled = pd.DataFrame({n: r.summary()["oof_mean"] for n, r in results.items()}).T[METRIC_COLS]
    pooled_sd = pd.DataFrame({n: r.summary()["oof_std_over_seeds"]
                              for n, r in results.items()}).T[METRIC_COLS]
    per_seed = pd.concat({n: r.repeat_metrics.set_index("seed")["mcrmse"]
                          for n, r in results.items()}, axis=1).T
    fold_mean = pd.DataFrame({n: r.summary()["fold_mean"] for n, r in results.items()}).T
    fold_sd = pd.DataFrame({n: r.summary()["fold_std"] for n, r in results.items()}).T
    fold_tbl = (res.shrunk.fold_metrics[["seed", "fold", "mcrmse"]]
                .rename(columns={"mcrmse": "E4_shrunk"})
                .merge(res.raw.fold_metrics[["seed", "fold", "mcrmse"]]
                       .rename(columns={"mcrmse": "E3_raw"}), on=["seed", "fold"])
                .merge(base.fold_metrics[["seed", "fold", "mcrmse"]]
                       .rename(columns={"mcrmse": "train_mean"}), on=["seed", "fold"]))
    fold_tbl["E4_minus_E3"] = fold_tbl.E4_shrunk - fold_tbl.E3_raw
    fold_tbl["E4_minus_base"] = fold_tbl.E4_shrunk - fold_tbl.train_mean
    per_fold_alpha = al_wide.copy()

    # Diagnostic ONLY (uses outer labels): pooled-outer alpha that would have been best.
    y = train.set_index(ID_COL).loc[combo[ID_COL], TARGETS].to_numpy(float)
    raw_p = combo[[f"pred_{t}_raw" for t in TARGETS]].to_numpy(float)
    means = (res.alphas.pivot_table(index=["seed", "fold"], columns="target", values="train_mean")
             [TARGETS])
    mrow = means.loc[list(zip(combo.seed, combo.fold))].to_numpy(float)
    diag = {}
    for j, t in enumerate(TARGETS):
        msk = ~np.isnan(y[:, j])
        r = [np.sqrt(np.mean((y[msk, j] - shrink(raw_p[msk, j], mrow[msk, j], a)) ** 2))
             for a in ALPHA_GRID]
        diag[t] = {"outer_hindsight_alpha": float(ALPHA_GRID[int(np.argmin(r))]),
                   "inner_selected_median": float(stab.loc[t, "median"])}
    diag = pd.DataFrame(diag).T

    lines = [
        f"# E4 auto-generated tables (folds hash `{res.raw.folds_hash}`)\n",
        (f"Nested: {cfg.n_splits} outer folds x seeds {list(cfg.seeds)}; {N_INNER} inner "
        f"site-grouped folds per outer training partition; alpha grid 0..1 step 0.05. "
        f"Runtime {runtime:.0f}s. E4 raw == saved E3 OOF: verified bit-identical.\n"),
        "## Pooled OOF RMSE (mean over seeds)\n", md(pooled),
        "\n## Pooled OOF RMSE, std over seeds\n", md(pooled_sd),
        "\n## Pooled OOF MCRMSE per seed\n", md(per_seed),
        "\n## Fold-level mean (15 outer folds)\n", md(fold_mean[METRIC_COLS]),
        "\n## Fold-level std\n", md(fold_sd[METRIC_COLS]),
        "\n## E4 shrunk vs E3 raw (fold-paired; negative = shrinkage better)\n",
        md(paired_vs(res.shrunk, res.raw)),
        "\n## E4 shrunk vs train-mean (fold-paired)\n", md(paired_vs(res.shrunk, base)),
        "\n## Outer-fold MCRMSE\n", md(fold_tbl.set_index(["seed", "fold"])),
        "\n## Selected alpha per (seed, outer fold)\n", md(per_fold_alpha, ".2f"),
        "\n## Alpha stability per target (15 selections)\n", md(stab, ".3f"),
        "\n## DIAGNOSTIC ONLY - uses outer labels, not a valid score\n",
        ("Alpha that would minimise pooled outer-OOF RMSE in hindsight, vs the median alpha "
        "chosen by inner CV. Used only to judge whether inner selection is well calibrated.\n"),
        md(diag, ".2f"),
    ]
    (CV_REPORT_DIR / "E4_tables.md").write_text("\n".join(lines) + "\n")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_rmse(pooled, FIG_DIR / "e4_rmse_before_after.png")
    plot_alphas(res.alphas, FIG_DIR / "e4_alpha_distribution.png")
    plot_folds(base, res.raw, res.shrunk, FIG_DIR / "e4_outer_fold_comparison.png")

    after = protected_hashes()
    if before != after:
        raise AssertionError("E1-E3 outputs were modified")
    (CV_REPORT_DIR / f"E4_run_check_{tag}.json").write_text(json.dumps({
        "e3_outputs_unchanged": True, "n_protected_files": len(after),
        "e4_raw_equals_e3": True, "runtime_s": round(runtime, 1),
        "inner_seeds": {f"{s}_{k}": inner_seed(s, k) for s in cfg.seeds for k in range(cfg.n_splits)},
    }, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
