"""E5: hurdle model for t_firms with nested site-grouped selection of calibration + shrinkage.

    uv run python scripts/run_e5_hurdle.py

Reads (never writes) E1-E4 outputs and verifies they are unchanged. Writes E5_* files, figures
and reports/cv/E5_tables.md.
"""

import hashlib
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from obscura.cv import CV_REPORT_DIR, OOF_DIR, CVConfig, load_or_create_folds, save_cv_result
from obscura.data import FIG_DIR, ID_COL, PROCESSED_DIR, TARGETS, load_tables
from obscura.hurdle import FLOOR_TOL, detect_floor, nested_hurdle_cv, xgb_hurdle_factory
from obscura.models import XGB_PARAMS
from obscura.reporting import md

TARGET = "t_firms"
# Stage 2 regressor: E3 settings unchanged.
REG_PARAMS = dict(XGB_PARAMS)
# Stage 1 classifier: E3 settings, except min_child_weight is a *hessian* sum. For squared error
# hessian = 1/row (50 rows/leaf); for logloss it is p(1-p) ~ 0.14 at the 17% base rate, so 7
# keeps roughly the same ~50 rows/leaf.
CLF_PARAMS = XGB_PARAMS | {"min_child_weight": 7, "objective": "binary:logistic",
                           "eval_metric": "logloss"}

C_BASE, C_E3, C_E4, C_E5R, C_E5 = "#9a9893", "#2a78d6", "#1baf7a", "#6250d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
PROTECTED_PREFIXES = ["E1_", "E2_", "E3_", "E4_", "train_mean_", "zero_"]


def protected_hashes() -> dict:
    files = []
    for pre in PROTECTED_PREFIXES:
        files += [*OOF_DIR.glob(f"{pre}*"), *CV_REPORT_DIR.glob(f"{pre}*")]
    files += [*PROCESSED_DIR.glob("E4_*"), *FIG_DIR.glob("e4_*"),
              CV_REPORT_DIR / "comparison_tables.md"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def style(ax, xgrid=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    (ax.xaxis if xgrid else ax.yaxis).grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def rmse(y, p):
    m = ~np.isnan(y)
    return float(np.sqrt(np.mean((y[m] - p[m]) ** 2))) if m.any() else float("nan")


def main() -> None:
    cfg = CVConfig.load()
    train, _, _, features = load_tables()
    folds = load_or_create_folds(train, cfg, create=False)
    before = protected_hashes()
    tag = f"cv{cfg.version}"

    # ---------------------------------------------------------------- 1. target inspection
    y_all = train[TARGET].to_numpy(float)
    floor, n_floor = detect_floor(y_all)
    lab = ~np.isnan(y_all)
    act = y_all[lab & (y_all > floor + FLOOR_TOL)]
    site = train.assign(active=y_all > floor + FLOOR_TOL).groupby("site_key").agg(
        n=("active", "size"), frac_active=("active", "mean"),
        site_min=(TARGET, "min"))
    inspection = {
        "n_rows": len(y_all), "n_labelled": int(lab.sum()), "n_missing": int((~lab).sum()),
        "floor": floor, "n_at_floor": n_floor, "frac_at_floor": n_floor / int(lab.sum()),
        "next_value_above_floor": float(act.min()), "n_above_floor": len(act),
        "above_floor_quantiles": {str(q): float(np.quantile(act, q))
                                  for q in (0, .05, .25, .5, .75, .95, 1)},
        "above_floor_mean": float(act.mean()), "above_floor_std": float(act.std()),
        "n_distinct_above": len(np.unique(act)),
        "n_sites": len(site),
        "sites_with_floor_rows": int((site.frac_active < 1).sum()),
        "sites_whose_min_equals_floor": int((np.abs(site.site_min - floor) <= FLOOR_TOL).sum()),
        "sites_never_active": int((site.frac_active == 0).sum()),
        "sites_always_active": int((site.frac_active == 1).sum()),
        "values_quantised_to_3dp": bool(np.allclose(y_all[lab] * 1000,
                                                    np.round(y_all[lab] * 1000))),
    }
    site.to_csv(CV_REPORT_DIR / f"E5_t_firms_site_activity_{tag}.csv")

    # ---------------------------------------------------------------- 2. nested hurdle CV
    t0 = time.time()
    res = nested_hurdle_cv(xgb_hurdle_factory(features, REG_PARAMS, CLF_PARAMS), train,
                           features, folds, cfg.seeds, target=TARGET, name="E5_hurdle")
    runtime = time.time() - t0
    assert res.raw.folds_hash == res.final.folds_hash
    e4_inner = pd.read_csv(PROCESSED_DIR / f"E4_inner_folds_{tag}.csv")
    inner_same = e4_inner.sort_values(["seed", "fold", ID_COL]).reset_index(drop=True).equals(
        res.inner_folds.sort_values(["seed", "fold", ID_COL]).reset_index(drop=True))

    # ---------------------------------------------------------------- comparators (read-only)
    def load_pred(name):
        o = pd.read_parquet(OOF_DIR / f"{name}_{tag}_oof.parquet")
        return o[[ID_COL, "seed", "fold", f"pred_{TARGET}"]].rename(
            columns={f"pred_{TARGET}": name})

    oof = res.oof.rename(columns={"train_mean": "fold_train_mean"})
    for name in ["train_mean", "E3_xgb_all", "E4_xgb_shrunk"]:
        oof = oof.merge(load_pred(name), on=[ID_COL, "seed", "fold"], how="left",
                        validate="one_to_one")
    assert not oof[["train_mean", "E3_xgb_all", "E4_xgb_shrunk"]].isna().any().any()
    methods = {"train_mean": "Train-mean baseline", "E3_xgb_all": "XGBoost regression (E3)",
               "E4_xgb_shrunk": "E4 shrunk regression", "pred_hurdle_raw": "E5 hurdle raw",
               "pred_hurdle_final": "E5 hurdle (nested calib + shrink)"}
    oof["is_floor"] = np.abs(oof.y - oof.floor) <= FLOOR_TOL  # outer-train floor; == global

    # ---------------------------------------------------------------- metrics
    def table(groupers):
        rows = []
        for key, g in oof.groupby(groupers):
            y = g.y.to_numpy(float)
            r = {k: v for k, v in zip(groupers, key if isinstance(key, tuple) else (key,))}
            for m in methods:
                p = g[m].to_numpy(float)
                r[m] = rmse(y, p)
                r[f"{m}__floor"] = rmse(np.where(g.is_floor, y, np.nan), p)
                r[f"{m}__above"] = rmse(np.where(~g.is_floor & g.y.notna(), y, np.nan), p)
            r["n_labelled"], r["n_above"] = int(g.y.notna().sum()), int((~g.is_floor & g.y.notna()).sum())
            rows.append(r)
        return pd.DataFrame(rows)

    fold_m = table(["seed", "fold"])
    seed_m = table(["seed"])
    pooled = seed_m[list(methods)].mean()
    pooled_sd = seed_m[list(methods)].std(ddof=0)
    split = pd.DataFrame({
        "overall": pooled,
        "floor rows": seed_m[[f"{m}__floor" for m in methods]].mean().to_numpy(),
        "above-floor rows": seed_m[[f"{m}__above" for m in methods]].mean().to_numpy(),
    }, index=list(methods))
    split.index = [methods[m] for m in split.index]

    def paired(a, b):
        d = fold_m[a] - fold_m[b]
        return {"mean_delta": d.mean(), "std_delta": d.std(ddof=1),
                "folds_better": f"{int((d < 0).sum())}/{len(d)}",
                "folds_worse": f"{int((d > 0).sum())}/{len(d)}"}

    pairs = pd.DataFrame({
        "E5 final vs E4": paired("pred_hurdle_final", "E4_xgb_shrunk"),
        "E5 final vs E3": paired("pred_hurdle_final", "E3_xgb_all"),
        "E5 final vs train-mean": paired("pred_hurdle_final", "train_mean"),
        "E5 raw vs E3": paired("pred_hurdle_raw", "E3_xgb_all"),
        "E5 raw vs E4": paired("pred_hurdle_raw", "E4_xgb_shrunk"),
    }).T

    # 5-target MCRMSE if E4's t_firms were replaced by E5 final (other targets = E4 shrunk)
    e4 = pd.read_parquet(OOF_DIR / f"E4_xgb_shrunk_{tag}_oof.parquet")
    e4 = e4.merge(oof[[ID_COL, "seed", "pred_hurdle_final"]], on=[ID_COL, "seed"])
    e4y = train.set_index(ID_COL).loc[e4[ID_COL], TARGETS].to_numpy(float)
    mc = {}
    for s, g in e4.assign(_i=np.arange(len(e4))).groupby("seed"):
        yy = e4y[g._i.to_numpy()]
        base5 = [rmse(yy[:, j], g[f"pred_{t}"].to_numpy()) for j, t in enumerate(TARGETS)]
        swap = list(base5)
        swap[TARGETS.index(TARGET)] = rmse(yy[:, TARGETS.index(TARGET)],
                                           g.pred_hurdle_final.to_numpy())
        mc[s] = {"E4 MCRMSE": np.mean(base5), "E4 + E5 t_firms MCRMSE": np.mean(swap)}
    mc = pd.DataFrame(mc).T
    mc.loc["mean"] = mc.mean()

    # ---------------------------------------------------------------- classifier diagnostics
    clf_rows = []
    for (s, k), g in oof.groupby(["seed", "fold"]):
        g = g[g.y.notna()]
        z = (~g.is_floor).astype(int).to_numpy()
        row = {"seed": s, "fold": k, "n": len(g), "base_rate": z.mean(),
               "mean_p_raw": g.p_raw.mean(), "mean_p_cal": g.p_cal.mean()}
        row["auc"] = roc_auc_score(z, g.p_raw) if 0 < z.sum() < len(z) else np.nan
        for c in ("raw", "cal"):
            p = np.clip(g[f"p_{c}"].to_numpy(), 1e-6, 1 - 1e-6)
            row[f"logloss_{c}"] = log_loss(z, p, labels=[0, 1])
            row[f"brier_{c}"] = brier_score_loss(z, p)
        act_g = g[~g.is_floor]
        row["stage2_rmse_mu"] = rmse(act_g.y.to_numpy(), act_g.mu.to_numpy())
        row["stage2_corr_mu"] = (np.corrcoef(act_g.y, act_g.mu)[0, 1] if len(act_g) > 2
                                 else np.nan)
        clf_rows.append(row)
    clf = pd.DataFrame(clf_rows)
    # stage-2 reference: constant = active mean of outer-train partition
    s2_ref = []
    for (s, k), g in oof.groupby(["seed", "fold"]):
        trm = oof[(oof.seed == s) & (oof.fold != k) & ~oof.is_floor & oof.y.notna()].y.mean()
        a = g[~g.is_floor & g.y.notna()]
        s2_ref.append(rmse(a.y.to_numpy(), np.full(len(a), trm)))
    clf["stage2_rmse_const"] = s2_ref

    # pooled reliability (10 equal-width bins), per seed then averaged
    bins = np.linspace(0, 1, 11)
    rel_rows = []
    for c in ("raw", "cal"):
        for s, g in oof[oof.y.notna()].groupby("seed"):
            b = np.clip(np.digitize(g[f"p_{c}"], bins) - 1, 0, 9)
            for i in range(10):
                m = b == i
                if m.any():
                    rel_rows.append({"prob": c, "seed": s, "bin": i, "n": int(m.sum()),
                                     "mean_pred": g[f"p_{c}"][m].mean(),
                                     "frac_active": (~g.is_floor)[m].mean()})
    rel = pd.DataFrame(rel_rows)

    # site-level vs within-site discrimination of stage 1 (raw probabilities)
    o2 = oof.merge(train[[ID_COL, "site_key"]], on=ID_COL).assign(
        z=lambda d: (~d.is_floor).astype(int))
    site_rows = []
    for s, g in o2.groupby("seed"):
        st = g.groupby("site_key").agg(p=("p_raw", "mean"), z=("z", "mean"))
        mixed = g.groupby("site_key").z.transform(lambda v: 0 < v.mean() < 1).astype(bool)
        gm = g[mixed]
        pc = gm.p_raw - gm.groupby("site_key").p_raw.transform("mean")
        site_rows.append({"seed": s,
                          "site_spearman_meanp_vs_active_frac": st.p.corr(st.z, method="spearman"),
                          "site_auc_any_activity": roc_auc_score(st.z > 0, st.p),
                          "within_site_auc_mixed_sites": roc_auc_score(gm.z, pc),
                          "n_mixed_sites": gm.site_key.nunique()})
    site_diag = pd.DataFrame(site_rows)

    sel = res.selections
    sel_summary = sel.groupby("calibration").alpha.agg(["count", "mean", "median", "min", "max"])

    # ---------------------------------------------------------------- save (E5_* only)
    meta = {"target": TARGET, "features": features, "reg_params": REG_PARAMS,
            "clf_params": CLF_PARAMS, "runtime_s": round(runtime, 1),
            "inner_folds_identical_to_E4": bool(inner_same)}
    save_cv_result(res.raw, cfg, meta)
    save_cv_result(res.final, cfg, meta)
    oof.to_parquet(OOF_DIR / f"E5_hurdle_full_{tag}_oof.parquet", index=False)
    fold_m.to_csv(CV_REPORT_DIR / f"E5_fold_metrics_all_methods_{tag}.csv", index=False)
    seed_m.to_csv(CV_REPORT_DIR / f"E5_pooled_metrics_all_methods_{tag}.csv", index=False)
    sel.to_csv(CV_REPORT_DIR / f"E5_selections_{tag}.csv", index=False)
    res.curves.to_csv(CV_REPORT_DIR / f"E5_inner_curves_{tag}.csv", index=False)
    clf.to_csv(CV_REPORT_DIR / f"E5_classifier_diagnostics_{tag}.csv", index=False)
    site_diag.to_csv(CV_REPORT_DIR / f"E5_classifier_site_diagnostics_{tag}.csv", index=False)
    rel.to_csv(CV_REPORT_DIR / f"E5_calibration_reliability_{tag}.csv", index=False)
    (CV_REPORT_DIR / f"E5_target_inspection_{tag}.json").write_text(
        json.dumps(inspection, indent=2))

    # ---------------------------------------------------------------- tables
    nice = lambda df: df.rename(index=methods)
    lines = [
        f"# E5 auto-generated tables (folds hash `{res.raw.folds_hash}`)\n",
        f"Target {TARGET}; runtime {runtime:.0f}s; inner folds identical to E4: {inner_same}.\n",
        "## Target inspection\n", "```json", json.dumps(inspection, indent=2), "```",
        "\n## Pooled OOF RMSE (mean over seeds) with seed std\n",
        md(nice(pd.DataFrame({"rmse": pooled, "std_over_seeds": pooled_sd}))),
        "\n## RMSE split by floor / above-floor rows (diagnostic; pooled, mean over seeds)\n",
        md(split),
        "\n## Fold-paired comparisons (negative = first better)\n", md(pairs),
        "\n## Outer-fold RMSE\n",
        md(fold_m.set_index(["seed", "fold"])[list(methods)].rename(columns=methods)),
        "\n## Effect on 5-target MCRMSE (other targets = E4 shrunk)\n", md(mc),
        "\n## Classifier (stage 1) and stage 2 diagnostics per outer fold\n",
        md(clf.set_index(["seed", "fold"]).drop(columns=["n"])),
        "\n## Classifier mean diagnostics\n",
        md(clf.drop(columns=["seed", "fold", "n"]).mean().to_frame("mean")),
        "\n## Stage-1 discrimination: between sites vs within sites\n",
        md(site_diag.set_index("seed")),
        "\n## Inner selections per outer fold\n",
        md(sel.set_index(["seed", "fold"])[["calibration", "alpha", "platt_slope",
                                            "platt_intercept", "inner_rmse_selected",
                                            "n_train_active", "train_floor"]]),
        "\n## Selection summary\n", md(sel_summary),
    ]
    (CV_REPORT_DIR / "E5_tables.md").write_text("\n".join(lines) + "\n")

    # ---------------------------------------------------------------- plots
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # (a) target distribution
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.hist(act, bins=40, color=C_E5, rwidth=0.9, label=f"above floor (n={len(act)})")
    ax.bar([floor], [n_floor], width=0.06, color=C_BASE, label=f"floor {floor} (n={n_floor})")
    ax.set_yscale("log")
    ax.set_xlabel("t_firms (z-score)", color=INK2, fontsize=9)
    ax.set_ylabel("rows (log scale)", color=INK2, fontsize=9)
    ax.set_title("t_firms: 82.6% of labelled rows sit at one exact floor value",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e5_t_firms_distribution.png")
    plt.close(fig)

    # (b) outer-fold RMSE, 5 methods
    order = fold_m.sort_values("train_mean").reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150,
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    yy = np.arange(len(order))
    for m, c, mk in [("train_mean", C_BASE, "o"), ("E3_xgb_all", C_E3, "o"),
                     ("E4_xgb_shrunk", C_E4, "o"), ("pred_hurdle_raw", C_E5R, "D"),
                     ("pred_hurdle_final", C_E5, "o")]:
        ax1.scatter(order[m], yy, s=34, color=c, marker=mk, label=methods[m],
                    edgecolor="white", lw=1.2, zorder=3)
    ax1.set_yticks(yy, [f"s{s} f{f}" for s, f in zip(order.seed, order.fold)], fontsize=8)
    ax1.set_xlabel("Outer-fold t_firms RMSE", color=INK2, fontsize=9)
    ax1.set_title("Outer-fold t_firms RMSE (sorted by baseline)", loc="left", fontsize=10,
                  color=INK)
    ax1.legend(frameon=False, fontsize=7.5, loc="lower right")
    style(ax1, xgrid=True)
    d = (fold_m.pred_hurdle_final - fold_m.E4_xgb_shrunk).to_numpy()
    o = np.argsort(d)
    ax2.barh(np.arange(len(d)), d[o], color=[C_E5 if v < 0 else C_E4 for v in d[o]], height=0.7)
    ax2.axvline(0, color=INK2, lw=0.8)
    ax2.set_yticks(np.arange(len(d)), [f"s{fold_m.seed[i]} f{fold_m.fold[i]}" for i in o],
                   fontsize=8)
    ax2.set_xlabel("E5 final − E4 RMSE (negative = hurdle better)", color=INK2, fontsize=9)
    ax2.set_title(f"Hurdle better than E4 in {(d < 0).sum()}/{len(d)} folds", loc="left",
                  fontsize=10, color=INK)
    style(ax2, xgrid=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e5_outer_fold_comparison.png")
    plt.close(fig)

    # (c) reliability
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (3, 3)))
    for c, col, lab_ in [("raw", C_E5R, "raw classifier"), ("cal", C_E5, "after nested choice")]:
        r = rel[rel.prob == c].groupby("bin").apply(
            lambda g: pd.Series({"x": np.average(g.mean_pred, weights=g.n),
                                 "y": np.average(g.frac_active, weights=g.n), "n": g.n.sum()}),
            include_groups=False)
        r = r[r.n >= 30 * len(cfg.seeds)]  # drop sparse bins (< ~30 rows per seed)
        ax.plot(r.x, r.y, color=col, lw=1.5, zorder=2)
        ax.scatter(r.x, r.y, s=12 + 120 * r.n / r.n.max(), color=col, edgecolor="white",
                   lw=1, zorder=3, label=lab_)
    ax.set_xlabel("Predicted P(active)", color=INK2, fontsize=9)
    ax.set_ylabel("Observed fraction active", color=INK2, fontsize=9)
    ax.set_title("Stage-1 reliability on outer folds\n(marker area = rows; bins < 30 rows/seed hidden)",
                 loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e5_calibration_reliability.png")
    plt.close(fig)

    # (d) RMSE split floor / above
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    cols_ = ["overall", "floor rows", "above-floor rows"]
    x = np.arange(len(cols_))
    w = 0.16
    for i, (m, c) in enumerate(zip(methods, [C_BASE, C_E3, C_E4, C_E5R, C_E5])):
        ax.bar(x + (i - 2) * w, split.loc[methods[m], cols_], w - 0.02, color=c, label=methods[m])
    ax.set_xticks(x, cols_, color=INK)
    ax.set_ylabel("RMSE (pooled, mean of seeds)", color=INK2, fontsize=9)
    ax.set_title("t_firms RMSE on floor vs above-floor rows (diagnostic)", loc="left",
                 fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e5_floor_split_rmse.png")
    plt.close(fig)

    # (e) selections
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=150)
    edges = np.append(np.round(np.linspace(0, 1, 21), 2) - 0.025, 1.025)
    for c, col in [("none", C_E5R), ("platt", C_E5)]:
        a = sel[sel.calibration == c].alpha
        if len(a):
            ax.hist(a, bins=edges, color=col, rwidth=0.85, alpha=0.9,
                    label=f"calibration = {c} ({len(a)})")
    ax.set_xlabel("Selected alpha (0 = train mean, 1 = hurdle prediction)", color=INK2,
                  fontsize=9)
    ax.set_ylabel("outer folds", color=INK2, fontsize=9)
    ax.set_title("Inner-CV selections for the hurdle model", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_xlim(-0.05, 1.05)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e5_selection_distribution.png")
    plt.close(fig)

    after = protected_hashes()
    if before != after:
        raise AssertionError("E1-E4 outputs were modified")
    (CV_REPORT_DIR / f"E5_run_check_{tag}.json").write_text(json.dumps({
        "e1_e4_outputs_unchanged": True, "n_protected_files": len(after),
        "inner_folds_identical_to_E4": bool(inner_same), "runtime_s": round(runtime, 1)},
        indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
