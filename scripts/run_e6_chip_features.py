"""E6: do per-chip SWIR features improve unseen-site prediction? (XGBoost + E4 nested shrinkage)

    uv run python scripts/extract_chip_features.py    # once (cached)
    uv run python scripts/run_e6_chip_features.py

Feature sets (each = 29 base features + a chip group):
  E6a_dist, E6b_bright, E6c_spatial, E6d_combined, E6e_combined_unmasked (masking ablation).
Reference = E4 (29 base features), read from its saved outputs; never rewritten.
"""

import hashlib
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from obscura.chip_features import CACHE_PATH, CONFIG_HASH, feature_groups, load_or_extract
from obscura.cv import (
    CV_REPORT_DIR,
    OOF_DIR,
    CVConfig,
    CVResult,
    load_or_create_folds,
    save_cv_result,
)
from obscura.data import (
    FIG_DIR,
    GROUP_COL,
    ID_COL,
    PROCESSED_DIR,
    PROJECT_ROOT,
    TARGETS,
    load_tables,
)
from obscura.models import XGB_PARAMS, check_features, xgb_factory
from obscura.reporting import METRIC_COLS, md, paired_vs
from obscura.shrinkage import ALPHA_GRID, N_INNER, nested_shrinkage_cv

SETS = {"E6a_dist": "dist", "E6b_bright": "bright", "E6c_spatial": "spatial",
        "E6d_combined": "combined", "E6e_combined_unmasked": "combined_unmasked"}
LABEL = {"E4": "E4 reference (29 base)", "E6a_dist": "+ B11/B12 distribution",
         "E6b_bright": "+ bright-pixel", "E6c_spatial": "+ spatial", "E6d_combined": "+ combined",
         "E6e_combined_unmasked": "+ combined, unmasked"}
COLORS = {"E6a_dist": "#2a78d6", "E6b_bright": "#eb6834", "E6c_spatial": "#1baf7a",
          "E6d_combined": "#6250d6", "E6e_combined_unmasked": "#e87ba4"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def protected_hashes() -> dict:
    files = [p for p in [*OOF_DIR.iterdir(), *CV_REPORT_DIR.iterdir(), *FIG_DIR.iterdir(),
                         *PROCESSED_DIR.iterdir()]
             if p.is_file() and not p.name.startswith(("E6", "e6", "chip_features"))]
    return {str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def load_saved(name: str, tag: str) -> CVResult:
    oof = pd.read_parquet(OOF_DIR / f"{name}_{tag}_oof.parquet")
    fm = pd.read_csv(CV_REPORT_DIR / f"{name}_{tag}_fold_metrics.csv")
    rm = pd.read_csv(CV_REPORT_DIR / f"{name}_{tag}_pooled_metrics.csv")
    return CVResult(name, "", fm, rm, oof)


def within_between(oof: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Per target: OOF corr overall / between site means / within site (demeaned). Mean of seeds."""
    o = oof.merge(train[[ID_COL, GROUP_COL, *TARGETS]], on=ID_COL)
    rows = []
    for t in TARGETS:
        acc = []
        for _, g in o[o[t].notna()].groupby("seed"):
            p, y = g[f"pred_{t}"], g[t]
            sm = g.groupby(GROUP_COL)[[f"pred_{t}", t]].mean()
            pc = p - g.groupby(GROUP_COL)[f"pred_{t}"].transform("mean")
            yc = y - g.groupby(GROUP_COL)[t].transform("mean")
            acc.append((np.corrcoef(p, y)[0, 1], np.corrcoef(sm.iloc[:, 0], sm.iloc[:, 1])[0, 1],
                        np.corrcoef(pc, yc)[0, 1] if pc.std() > 0 else np.nan))
        a = np.nanmean(np.array(acc), axis=0)
        rows.append({"target": t, "corr": a[0], "corr_between_site": a[1], "corr_within_site": a[2]})
    return pd.DataFrame(rows).set_index("target")


def per_site_delta(a: pd.DataFrame, b: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Per site and target: RMSE(a) - RMSE(b) over that site's labelled rows, all seeds pooled."""
    m = a.merge(b, on=[ID_COL, "seed", "fold"], suffixes=("_a", "_b")).merge(
        train[[ID_COL, GROUP_COL, *TARGETS]], on=ID_COL)
    rows = []
    for site, g in m.groupby(GROUP_COL):
        r = {GROUP_COL: site}
        for t in TARGETS:
            gg = g[g[t].notna()]
            if len(gg):
                r[t] = (np.sqrt(((gg[t] - gg[f"pred_{t}_a"]) ** 2).mean())
                        - np.sqrt(((gg[t] - gg[f"pred_{t}_b"]) ** 2).mean()))
                r[f"sse_{t}"] = (((gg[t] - gg[f"pred_{t}_a"]) ** 2).sum()
                                 - ((gg[t] - gg[f"pred_{t}_b"]) ** 2).sum())
        rows.append(r)
    return pd.DataFrame(rows).set_index(GROUP_COL)


def style(ax, xgrid=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    (ax.xaxis if xgrid else ax.yaxis).grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    cfg = CVConfig.load()
    tag = f"cv{cfg.version}"
    train, test, _, base = load_tables()
    folds = load_or_create_folds(train, cfg, create=False)
    before = protected_hashes()

    chip = load_or_extract(pd.concat([train[ID_COL], test[ID_COL]]).tolist())
    groups = feature_groups([c for c in chip if c != ID_COL])
    data = train.merge(chip, on=ID_COL, how="left", validate="one_to_one")
    assert len(data) == len(train) and data[ID_COL].tolist() == train[ID_COL].tolist()
    chip_cols = [c for c in chip if c != ID_COL]
    assert not data[chip_cols].isna().all(axis=1).any(), "rows without chip features"

    e4_inner = pd.read_csv(PROCESSED_DIR / f"E4_inner_folds_{tag}.csv")
    ref = load_saved("E4_xgb_shrunk", tag)
    ref_raw = load_saved("E4_xgb_raw", tag)
    results, raws, alphas, imps, runtimes, inner_same = {}, {}, {}, {}, {}, {}
    only = set(sys.argv[1:])
    for name, grp in SETS.items():
        if only and name not in only:
            continue
        feats = base + groups[grp]
        check_features(feats)
        t0 = time.time()
        r = nested_shrinkage_cv(xgb_factory(feats), data, feats, folds, cfg.seeds, name=name)
        runtimes[name] = round(time.time() - t0, 1)
        inner_same[name] = e4_inner.sort_values(["seed", "fold", ID_COL]).reset_index(
            drop=True).equals(r.inner_folds.sort_values(["seed", "fold", ID_COL])
                              .reset_index(drop=True))
        meta = {"features": feats, "n_features": len(feats), "chip_group": grp,
                "chip_config_hash": CONFIG_HASH, "params": XGB_PARAMS,
                "alpha_grid": ALPHA_GRID.tolist(), "n_inner": N_INNER,
                "runtime_s": runtimes[name], "inner_folds_identical_to_E4": inner_same[name]}
        save_cv_result(r.raw, cfg, meta)
        save_cv_result(r.shrunk, cfg, meta)
        r.alphas.to_csv(CV_REPORT_DIR / f"{name}_alphas_{tag}.csv", index=False)
        r.importance.to_csv(CV_REPORT_DIR / f"{name}_importance_{tag}.csv", index=False)
        results[name], raws[name], alphas[name], imps[name] = r.shrunk, r.raw, r.alphas, r.importance
        print(f"{name}: {len(feats)} feats, {runtimes[name]}s, shrunk MCRMSE "
              f"{r.shrunk.summary().loc['mcrmse', 'oof_mean']:.4f} "
              f"(raw {r.raw.summary().loc['mcrmse', 'oof_mean']:.4f})", flush=True)

    # ---------------------------------------------------------------- tables
    allres = {"E4": ref, **results}
    pooled = pd.DataFrame({n: r.repeat_metrics[METRIC_COLS].mean() for n, r in allres.items()}).T
    pooled_sd = pd.DataFrame({n: r.repeat_metrics[METRIC_COLS].std(ddof=0)
                              for n, r in allres.items()}).T
    raw_pooled = pd.DataFrame({n: r.repeat_metrics[METRIC_COLS].mean()
                               for n, r in {"E4": ref_raw, **raws}.items()}).T
    delta = pooled.drop(index="E4") - pooled.loc["E4"]
    paired = {n: paired_vs(r, ref) for n, r in results.items()}
    fold_better = pd.DataFrame({n: p["folds_better"] for n, p in paired.items()}).T
    fold_mean_delta = pd.DataFrame({n: p["mean_delta"] for n, p in paired.items()}).T.astype(float)
    fold_sd_delta = pd.DataFrame({n: p["std_delta"] for n, p in paired.items()}).T.astype(float)
    alpha_tbl = pd.DataFrame({n: a.groupby("target").alpha.median() for n, a in alphas.items()}).T
    e4_alpha = pd.read_csv(CV_REPORT_DIR / f"E4_alphas_{tag}.csv").groupby("target").alpha.median()
    alpha_tbl.loc["E4"] = e4_alpha
    alpha_tbl = alpha_tbl.loc[["E4", *alphas], TARGETS]

    # importance: share of gain from chip features per target
    imp_share = {}
    top_chip = {}
    for n, imp in imps.items():
        cc = [c for c in imp.feature.unique() if c not in base]
        g = imp.drop(columns=["seed", "fold"]).groupby("feature").mean()
        imp_share[n] = g.loc[g.index.isin(cc)].sum()
        top_chip[n] = {t: ", ".join(f"{f} ({v:.3f})" for f, v in
                                    g.loc[g.index.isin(cc), t].nlargest(3).items())
                       for t in TARGETS}
    imp_share = pd.DataFrame(imp_share).T[TARGETS]

    # site-generalisation diagnostics (combined set vs E4)
    best = "E6d_combined" if "E6d_combined" in results else next(iter(results))
    wb = pd.concat({"E4": within_between(ref.oof, train),
                    best: within_between(results[best].oof, train)}, axis=1)
    site_d = per_site_delta(results[best].oof, ref.oof, train)
    site_summary = pd.DataFrame({
        t: {"sites_better": int((site_d[t] < 0).sum()), "sites_worse": int((site_d[t] > 0).sum()),
            "n_sites": int(site_d[t].notna().sum()),
            "median_site_delta": float(site_d[t].median()),
            "share_of_total_SSE_gain_from_top3_sites": (
                float(site_d[f"sse_{t}"].nsmallest(3).clip(upper=0).sum()
                      / site_d[f"sse_{t}"].sum()) if site_d[f"sse_{t}"].sum() < 0 else np.nan)}
        for t in TARGETS}).T
    site_d.to_csv(CV_REPORT_DIR / f"E6_per_site_delta_{best}_vs_E4_{tag}.csv")

    q = pd.read_csv(CV_REPORT_DIR / "E6_feature_descriptions.csv").set_index("feature")
    bss = {n: float(q.loc[groups[g], "between_site_share"].median()) for n, g in SETS.items()}

    lines = [
        (f"# E6 auto-generated tables (folds hash `{results[best].folds_hash}`, "
        f"chip config `{CONFIG_HASH}`)\n"),
        f"Runtimes (s): {runtimes}. Inner folds identical to E4: {inner_same}.\n",
        "## Pooled OOF RMSE after nested shrinkage (mean over 3 seeds)\n",
        md(pooled.rename(index=LABEL)),
        "\n## Std over seeds\n", md(pooled_sd.rename(index=LABEL)),
        "\n## Change vs E4 (pooled; negative = better)\n", md(delta.rename(index=LABEL)),
        "\n## Raw (unshrunk) pooled OOF RMSE\n", md(raw_pooled.rename(index=LABEL)),
        "\n## Fold-paired vs E4: mean delta (15 outer folds)\n",
        md(fold_mean_delta.rename(index=LABEL)),
        "\n## Fold-paired vs E4: std of delta\n", md(fold_sd_delta.rename(index=LABEL)),
        "\n## Fold-paired vs E4: folds better\n", md(fold_better.rename(index=LABEL)),
        "\n## Median selected alpha per target\n", md(alpha_tbl.rename(index=LABEL), ".2f"),
        "\n## Share of outer-model gain from chip features (mean over 15 refits)\n",
        md(imp_share.rename(index=LABEL), ".3f"),
        "\n## Top-3 chip features by gain share per target\n",
        md(pd.DataFrame(top_chip).T.rename(index=LABEL)),
        "\n## Median between-site variance share of each chip group (from quality report)\n",
        md(pd.Series(bss).rename(index=LABEL).to_frame("median_between_site_share"), ".3f"),
        f"\n## Site generalisation: OOF correlation, E4 vs {best} (mean of seeds)\n", md(wb, ".3f"),
        f"\n## Per-site RMSE change, {best} vs E4 (81 unseen-site evaluations, seeds pooled)\n",
        md(site_summary, ".3f"),
    ]
    (CV_REPORT_DIR / "E6_tables.md").write_text("\n".join(lines) + "\n")
    for nm, df in [("pooled", pooled), ("delta_vs_E4", delta), ("fold_mean_delta", fold_mean_delta),
                   ("folds_better", fold_better), ("alpha_median", alpha_tbl),
                   ("chip_importance_share", imp_share), ("within_between_corr", wb),
                   ("per_site_summary", site_summary)]:
        df.to_csv(CV_REPORT_DIR / f"E6_{nm}_{tag}.csv")

    # ---------------------------------------------------------------- plots
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = list(results)
    # (a) per-target change vs E4 (fold-paired mean delta with +/- 1 SE)
    cols = METRIC_COLS
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    x = np.arange(len(cols))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        mu = fold_mean_delta.loc[n, cols].to_numpy(float)
        se = fold_sd_delta.loc[n, cols].to_numpy(float) / np.sqrt(15)
        ax.bar(x + (i - (len(names) - 1) / 2) * w, mu, w - 0.02, yerr=se, color=COLORS[n],
               label=LABEL[n], error_kw={"lw": 0.8, "ecolor": INK2})
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [c.replace("rmse_", "") for c in cols], color=INK)
    ax.set_ylabel("RMSE change vs E4 (negative = better)", color=INK2, fontsize=9)
    ax.set_title("Chip feature sets vs E4: fold-paired mean change (±1 SE, 15 outer folds)",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e6_delta_vs_e4_by_target.png")
    plt.close(fig)

    # (b) outer-fold MCRMSE deltas per set
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    for i, n in enumerate(names):
        m = results[n].fold_metrics.merge(ref.fold_metrics, on=["seed", "fold"],
                                          suffixes=("", "_e4"))
        d = (m.mcrmse - m.mcrmse_e4).to_numpy()
        jitter = (np.random.default_rng(0).random(len(d)) - 0.5) * 0.3
        ax.scatter(d, i + jitter, s=26, color=COLORS[n], edgecolor="white", lw=1, zorder=3)
        ax.plot([d.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.5, zorder=4)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(names)), [LABEL[n] for n in names], fontsize=8.5)
    ax.set_xlabel("Outer-fold MCRMSE change vs E4 (negative = better; bar = mean)", color=INK2,
                  fontsize=9)
    ax.set_title("Outer-fold consistency (15 folds per set)", loc="left", fontsize=11, color=INK)
    style(ax, xgrid=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e6_outer_fold_mcrmse_delta.png")
    plt.close(fig)

    # (c) chip importance share per target
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    x = np.arange(len(TARGETS))
    for i, n in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * w, imp_share.loc[n, TARGETS], w - 0.02,
               color=COLORS[n], label=LABEL[n])
    ax.set_xticks(x, TARGETS, color=INK)
    ax.set_ylabel("share of total gain", color=INK2, fontsize=9)
    ax.set_title("How much of each model's gain comes from chip features", loc="left",
                 fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e6_chip_importance_share.png")
    plt.close(fig)

    # (d) per-site deltas (combined vs E4) per target
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(12, 3.4), dpi=150, sharey=False)
    for ax, t in zip(axes, TARGETS):
        v = site_d[t].dropna().sort_values().to_numpy()
        ax.bar(np.arange(len(v)), v, color=np.where(v < 0, COLORS[best], "#9a9893"), width=1.0)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{t}\n{(v < 0).sum()} better / {(v > 0).sum()} worse", fontsize=9,
                     color=INK)
        ax.set_xticks([])
        style(ax)
    axes[0].set_ylabel("site RMSE change vs E4", color=INK2, fontsize=9)
    fig.suptitle(f"Per-site change ({LABEL[best]} vs E4), sites sorted; each site is unseen "
                 "when evaluated", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e6_per_site_delta.png")
    plt.close(fig)

    after = protected_hashes()
    if before != after:
        changed = [k for k in before if before.get(k) != after.get(k)]
        raise AssertionError(f"protected outputs modified: {changed[:5]}")
    (CV_REPORT_DIR / f"E6_run_check_{tag}.json").write_text(json.dumps({
        "earlier_outputs_unchanged": True, "n_protected_files": len(after),
        "chip_cache": str(CACHE_PATH.relative_to(PROJECT_ROOT)), "chip_config_hash": CONFIG_HASH,
        "inner_folds_identical_to_E4": inner_same, "runtime_s": runtimes}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
