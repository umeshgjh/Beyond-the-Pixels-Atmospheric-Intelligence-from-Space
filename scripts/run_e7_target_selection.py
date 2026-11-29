"""E7: nested per-target feature-set selection among F0..F5 (XGBoost + E4 shrinkage inside).

    uv run python scripts/run_e7_target_selection.py

Uses the cached chip features (no image re-extraction; verified by cache mtime). Reads E4/E6
outputs read-only for comparison and verifies they are unchanged. Writes E7_* files only.
"""

import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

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
from obscura.models import XGB_PARAMS, xgb_factory
from obscura.reporting import METRIC_COLS, md, paired_vs, per_site_delta, within_between
from obscura.selection import nested_feature_set_cv
from obscura.shrinkage import ALPHA_GRID, N_INNER

CANDIDATE_GROUPS = {"F0": None, "F1": "dist", "F2": "bright", "F3": "spatial",
                    "F4": "combined", "F5": "combined_unmasked"}
CAND_LABEL = {"F0": "F0 base 29", "F1": "F1 +dist", "F2": "F2 +bright", "F3": "F3 +spatial",
              "F4": "F4 +combined", "F5": "F5 +combined unmasked"}
# corresponding saved single-set runs (for bit-identity verification)
SAVED_EQUIV = {"F0": "E4_xgb_shrunk", "F1": "E6a_dist_shrunk", "F2": "E6b_bright_shrunk",
               "F3": "E6c_spatial_shrunk", "F4": "E6d_combined_shrunk",
               "F5": "E6e_combined_unmasked_shrunk"}
COMPARE = {"E4": "E4_xgb_shrunk", "E6d": "E6d_combined_shrunk",
           "E6e": "E6e_combined_unmasked_shrunk"}
MODEL_LABEL = {"E4": "E4 (29 base)", "E6d": "E6 combined masked", "E6e": "E6 combined unmasked",
               "E7": "E7 per-target selected"}
CAND_COLORS = ["#9a9893", "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4"]
MODEL_COLORS = {"E4": "#9a9893", "E6d": "#6250d6", "E6e": "#e87ba4", "E7": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def protected_hashes() -> dict:
    files = [p for d in (OOF_DIR, CV_REPORT_DIR, FIG_DIR, PROCESSED_DIR) for p in d.iterdir()
             if p.is_file() and not p.name.startswith(("E7", "e7"))]
    return {str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def load_saved(name, tag) -> CVResult:
    return CVResult(name, "", pd.read_csv(CV_REPORT_DIR / f"{name}_{tag}_fold_metrics.csv"),
                    pd.read_csv(CV_REPORT_DIR / f"{name}_{tag}_pooled_metrics.csv"),
                    pd.read_parquet(OOF_DIR / f"{name}_{tag}_oof.parquet"))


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

    cache_mtime = CACHE_PATH.stat().st_mtime_ns
    chip = load_or_extract(pd.concat([train[ID_COL], test[ID_COL]]).tolist())
    assert CACHE_PATH.stat().st_mtime_ns == cache_mtime, "chip features were re-extracted"
    groups = feature_groups([c for c in chip if c != ID_COL])
    data = train.merge(chip, on=ID_COL, how="left", validate="one_to_one")
    assert data[ID_COL].tolist() == train[ID_COL].tolist()
    candidates = {c: base + (groups[g] if g else []) for c, g in CANDIDATE_GROUPS.items()}

    # Optional debugging checkpoint (off by default): E7_CHECKPOINT=<path> reuses a pickled result.
    ckpt = os.environ.get("E7_CHECKPOINT")
    if ckpt and Path(ckpt).exists():
        res, runtime = pickle.loads(Path(ckpt).read_bytes())
    else:
        t0 = time.time()
        res = nested_feature_set_cv(candidates, xgb_factory, data, folds, cfg.seeds, name="E7",
                                    progress=lambda m: print(m, flush=True))
        runtime = time.time() - t0
        if ckpt:
            Path(ckpt).write_bytes(pickle.dumps((res, runtime)))

    # ---------------------------------------------------------------- verification
    e4_inner = pd.read_csv(PROCESSED_DIR / f"E4_inner_folds_{tag}.csv")
    inner_same = e4_inner.sort_values(["seed", "fold", ID_COL]).reset_index(drop=True).equals(
        res.inner_folds.sort_values(["seed", "fold", ID_COL]).reset_index(drop=True))
    cand_equal = {c: bool(load_saved(SAVED_EQUIV[c], tag).oof.equals(res.candidates[c].oof))
                  for c in candidates}
    # cross-check: selections reproduced from saved E4/E6 inner RMSEs
    alpha_files = {"F0": "E4_alphas", "F1": "E6a_dist_alphas", "F2": "E6b_bright_alphas",
                   "F3": "E6c_spatial_alphas", "F4": "E6d_combined_alphas",
                   "F5": "E6e_combined_unmasked_alphas"}
    saved_alpha = {c: pd.read_csv(CV_REPORT_DIR / f"{alpha_files[c]}_{tag}.csv")
                   for c in candidates}
    stacked = pd.concat({c: a.set_index(["seed", "fold", "target"])["inner_rmse_selected"]
                         for c, a in saved_alpha.items()}, axis=1)
    from_saved = stacked.apply(lambda r: r.index[int(np.flatnonzero(
        r.to_numpy() <= r.min() + 1e-12)[0])], axis=1).rename("selected_from_saved")
    sel_check = res.selections.set_index(["seed", "fold", "target"])["selected"].sort_index()
    selections_match_saved = bool((from_saved.sort_index() == sel_check).all())

    # ---------------------------------------------------------------- save E7 outputs
    meta = {"candidates": {c: len(f) for c, f in candidates.items()},
            "candidate_groups": CANDIDATE_GROUPS, "chip_config_hash": CONFIG_HASH,
            "params": XGB_PARAMS, "alpha_grid": ALPHA_GRID.tolist(), "n_inner": N_INNER,
            "runtime_s": round(runtime, 1), "n_model_fits": res.n_model_fits,
            "inner_folds_identical_to_E4": bool(inner_same)}
    save_cv_result(res.selected, cfg, meta)
    save_cv_result(res.selected_raw, cfg, meta)
    res.selections.to_csv(CV_REPORT_DIR / f"E7_selections_{tag}.csv", index=False)
    res.importance.to_csv(CV_REPORT_DIR / f"E7_importance_{tag}.csv", index=False)
    sel_wide = res.selections.pivot_table(index=["seed", "fold"], columns="target",
                                          values="selected", aggfunc="first")[TARGETS]
    oof = res.selected.oof.merge(sel_wide.add_prefix("set_").reset_index(), on=["seed", "fold"])
    oof.to_parquet(OOF_DIR / f"E7_selected_with_sets_{tag}_oof.parquet", index=False)

    # ---------------------------------------------------------------- comparisons
    models = {k: load_saved(v, tag) for k, v in COMPARE.items()} | {"E7": res.selected}
    pooled = pd.DataFrame({k: r.repeat_metrics[METRIC_COLS].mean() for k, r in models.items()}).T
    pooled_sd = pd.DataFrame({k: r.repeat_metrics[METRIC_COLS].std(ddof=0)
                              for k, r in models.items()}).T
    per_seed = pd.concat({k: r.repeat_metrics.set_index("seed")["mcrmse"]
                          for k, r in models.items()}, axis=1).T
    pairs = {f"E7 vs {k}": paired_vs(res.selected, models[k]) for k in COMPARE}
    pair_mean = pd.DataFrame({k: v["mean_delta"] for k, v in pairs.items()}).T.astype(float)
    pair_better = pd.DataFrame({k: v["folds_better"] for k, v in pairs.items()}).T
    pair_worse = pd.DataFrame({k: v["folds_worse"] for k, v in pairs.items()}).T
    fold_tbl = res.selected.fold_metrics[["seed", "fold", "mcrmse"]].rename(
        columns={"mcrmse": "E7"})
    for k, r in models.items():
        if k != "E7":
            fold_tbl = fold_tbl.merge(r.fold_metrics[["seed", "fold", "mcrmse"]].rename(
                columns={"mcrmse": k}), on=["seed", "fold"])
    for k in COMPARE:
        fold_tbl[f"E7_minus_{k}"] = fold_tbl.E7 - fold_tbl[k]

    # ---------------------------------------------------------------- stability
    freq = (res.selections.groupby(["target", "selected"]).size().unstack(fill_value=0)
            .reindex(index=TARGETS, columns=list(candidates), fill_value=0))
    modal = freq.idxmax(axis=1)
    modal_share = freq.max(axis=1) / freq.sum(axis=1)
    p = freq.div(freq.sum(axis=1), axis=0)
    entropy = -(p * np.log2(p.where(p > 0, 1))).sum(axis=1)
    per_seed_modal = res.selections.groupby(["target", "seed"]).selected.agg(
        lambda s: s.value_counts().idxmax()).unstack()
    stab = pd.DataFrame({"modal_set": modal, "modal_share": modal_share,
                         "n_distinct_sets": (freq > 0).sum(axis=1), "entropy_bits": entropy}
                        ).join(per_seed_modal.add_prefix("modal_seed"))
    # inner RMSE margin between best and runner-up (how decisive is the choice?)
    rm = res.selections[[f"inner_rmse_{c}" for c in candidates]].to_numpy()
    srt = np.sort(rm, axis=1)
    res.selections["inner_margin"] = srt[:, 1] - srt[:, 0]
    res.selections["inner_gain_vs_F0"] = res.selections["inner_rmse_F0"] - srt[:, 0]
    margin = res.selections.groupby("target")[["inner_margin", "inner_gain_vs_F0"]].median()

    # ---------------------------------------------------------------- importance
    imp = res.importance.copy()
    grp_of = {f: g for g in ("dist", "bright", "spatial") for f in groups[g]}
    grp_of |= {f: "unmasked" for f in groups["combined_unmasked"] if f not in grp_of}
    imp["group"] = imp.feature.map(grp_of).fillna("base")
    # average over the 15 selected models per target (features absent in a model count as 0)
    n_models = imp.groupby("target")[["seed", "fold"]].apply(
        lambda d: len(d.drop_duplicates()))
    grp_share = (imp.groupby(["target", "group"]).gain_share.sum()
                 .div(n_models, level="target").unstack(fill_value=0).reindex(TARGETS))
    top_feats = (imp.groupby(["target", "feature"]).gain_share.sum()
                 .div(n_models, level="target"))
    top = {t: ", ".join(f"{f} ({v:.3f})" for f, v in top_feats[t].nlargest(5).items())
           for t in TARGETS}

    # ---------------------------------------------------------------- unseen-site checks
    wb = pd.concat({"E4": within_between(models["E4"].oof, train),
                    "E7": within_between(res.selected.oof, train)}, axis=1)
    site_d = per_site_delta(res.selected.oof, models["E4"].oof, train)
    site_sum = pd.DataFrame({t: {"sites_better": int((site_d[t] < 0).sum()),
                                 "sites_worse": int((site_d[t] > 0).sum()),
                                 "median_site_delta": float(site_d[t].median())}
                             for t in TARGETS}).T
    order = site_d["sse_t_firms"].sort_values().index
    m = res.selected.oof.merge(models["E4"].oof, on=[ID_COL, "seed", "fold"],
                               suffixes=("_s", "_e")).merge(
        train[[ID_COL, GROUP_COL, *TARGETS]], on=ID_COL)

    def mc(g, suf):
        return g.groupby("seed").apply(lambda x: np.mean([np.sqrt(np.nanmean(
            (x[t] - x[f"pred_{t}_{suf}"]) ** 2)) for t in TARGETS]), include_groups=False).mean()

    excl = pd.DataFrame({f"exclude top-{k} t_firms-gain sites": {
        "E4 MCRMSE": mc(m[~m[GROUP_COL].isin(set(order[:k]))], "e"),
        "E7 MCRMSE": mc(m[~m[GROUP_COL].isin(set(order[:k]))], "s")} for k in (0, 3, 10)}).T
    excl["delta"] = excl["E7 MCRMSE"] - excl["E4 MCRMSE"]

    # ---------------------------------------------------------------- write tables
    for nm, df in [("pooled", pooled), ("pooled_sd", pooled_sd), ("per_seed_mcrmse", per_seed),
                   ("paired_mean_delta", pair_mean), ("paired_folds_better", pair_better),
                   ("paired_folds_worse", pair_worse), ("fold_mcrmse", fold_tbl),
                   ("selection_frequency", freq), ("selection_stability", stab),
                   ("selection_margin", margin), ("importance_group_share", grp_share),
                   ("within_between_corr", wb), ("per_site_summary", site_sum),
                   ("exclusion_check", excl)]:
        df.to_csv(CV_REPORT_DIR / f"E7_{nm}_{tag}.csv")
    site_d.to_csv(CV_REPORT_DIR / f"E7_per_site_delta_vs_E4_{tag}.csv")
    res.selections.to_csv(CV_REPORT_DIR / f"E7_selections_{tag}.csv", index=False)

    lines = [
        (f"# E7 auto-generated tables (folds hash `{res.selected.folds_hash}`, chip config "
        f"`{CONFIG_HASH}`)\n"),
        (f"Runtime {runtime:.0f}s; {res.n_model_fits} XGBoost fits (6 candidates x (5 inner + 1 "
        f"refit) x 5 targets x 15 outer folds). Inner folds identical to E4: {inner_same}. "
        f"Candidate predictions bit-identical to saved E4/E6 runs: {cand_equal}. Selections "
        f"reproduced from saved E4/E6 inner RMSEs: {selections_match_saved}.\n"),
        "## Candidates\n",
        md(pd.DataFrame({"n_features": {c: len(f) for c, f in candidates.items()},
                         "chip_group": {c: str(g) for c, g in CANDIDATE_GROUPS.items()}})),
        "\n## Pooled OOF RMSE (mean over seeds)\n", md(pooled.rename(index=MODEL_LABEL)),
        "\n## Std over seeds\n", md(pooled_sd.rename(index=MODEL_LABEL)),
        "\n## Pooled MCRMSE per seed\n", md(per_seed.rename(index=MODEL_LABEL)),
        "\n## Fold-paired mean delta (negative = E7 better)\n", md(pair_mean),
        "\n## Folds where E7 is better\n", md(pair_better),
        "\n## Folds where E7 is worse\n", md(pair_worse),
        "\n## Outer-fold MCRMSE\n", md(fold_tbl.set_index(["seed", "fold"])),
        "\n## Selection frequency (15 outer folds per target)\n", md(freq),
        "\n## Selection stability\n", md(stab, ".3f"),
        "\n## Inner RMSE margins (median): best vs runner-up, best vs F0\n", md(margin, ".4f"),
        "\n## Selected set per (seed, fold)\n", md(sel_wide),
        "\n## Gain share by feature group in the selected models (mean of 15)\n",
        md(grp_share, ".3f"),
        "\n## Top-5 features by gain share in the selected models\n",
        md(pd.Series(top).to_frame("top features")),
        "\n## OOF correlation: overall / between-site / within-site\n", md(wb, ".3f"),
        "\n## Per-site RMSE change, E7 vs E4 (seeds pooled; each site unseen when evaluated)\n",
        md(site_sum, ".3f"),
        "\n## Exclusion check (sites with largest E6/E7 t_firms gain removed)\n", md(excl),
    ]
    (CV_REPORT_DIR / "E7_tables.md").write_text("\n".join(lines) + "\n")

    # ---------------------------------------------------------------- plots
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cands = list(candidates)
    # (a) selection grid: rows = target, cols = (seed, fold)
    grid = sel_wide.T.replace({c: i for i, c in enumerate(cands)}).astype(int)
    fig, ax = plt.subplots(figsize=(11, 3.4), dpi=150)
    ax.imshow(grid.to_numpy(), cmap=ListedColormap(CAND_COLORS), vmin=-0.5,
              vmax=len(cands) - 0.5, aspect="auto")
    ax.set_yticks(range(len(TARGETS)), TARGETS, fontsize=9)
    ax.set_xticks(range(grid.shape[1]), [f"s{s}f{f}" for s, f in grid.columns], fontsize=7.5,
                  rotation=90)
    for y in range(grid.shape[0]):
        for x in range(grid.shape[1]):
            ax.text(x, y, cands[grid.iat[y, x]], ha="center", va="center", fontsize=7,
                    color="white")
    for xline in (4.5, 9.5):
        ax.axvline(xline, color="white", lw=3)
    ax.set_title("Feature set selected by inner CV for each target and outer fold",
                 loc="left", fontsize=11, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CAND_COLORS[i]) for i in range(len(cands))]
    ax.legend(handles, [CAND_LABEL[c] for c in cands], frameon=False, fontsize=7.5, ncol=6,
              loc="upper left", bbox_to_anchor=(0, -0.28))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e7_selection_grid.png")
    plt.close(fig)

    # (b) selection frequency stacked bars
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    left = np.zeros(len(TARGETS))
    for i, c in enumerate(cands):
        v = freq[c].to_numpy()
        ax.barh(range(len(TARGETS)), v, left=left, color=CAND_COLORS[i], label=CAND_LABEL[c],
                edgecolor="white", lw=1.5, height=0.65)
        left += v
    ax.set_yticks(range(len(TARGETS)), TARGETS)
    ax.invert_yaxis()
    ax.set_xlabel("outer folds (of 15)", color=INK2, fontsize=9)
    ax.set_title("Selection frequency per target", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2))
    style(ax, xgrid=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e7_selection_frequency.png")
    plt.close(fig)

    # (c) per-target RMSE for the four models
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    x = np.arange(len(METRIC_COLS))
    w = 0.2
    for i, k in enumerate(models):
        ax.bar(x + (i - 1.5) * w, pooled.loc[k, METRIC_COLS], w - 0.02, color=MODEL_COLORS[k],
               label=MODEL_LABEL[k])
    ax.set_xticks(x, [c.replace("rmse_", "") for c in METRIC_COLS], color=INK)
    ax.set_ylim(0.55, 1.1)
    ax.set_ylabel("Pooled OOF RMSE", color=INK2, fontsize=9)
    ax.set_title("Per-target RMSE: E4, E6 combined (masked/unmasked), E7 selected",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e7_per_target_rmse.png")
    plt.close(fig)

    # (d) fold-paired MCRMSE deltas
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    for i, k in enumerate(COMPARE):
        d = fold_tbl[f"E7_minus_{k}"].to_numpy()
        jit = (np.random.default_rng(i).random(len(d)) - 0.5) * 0.3
        ax.scatter(d, i + jit, s=26, color=MODEL_COLORS[k], edgecolor="white", lw=1, zorder=3)
        ax.plot([d.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.5, zorder=4)
        ax.text(d.max() + 0.002, i,
                f"{(d < 0).sum()}/15 better", va="center", fontsize=8, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(COMPARE)), [f"E7 − {MODEL_LABEL[k]}" for k in COMPARE], fontsize=8.5)
    ax.set_xlabel("Outer-fold MCRMSE difference (negative = E7 better; bar = mean)",
                  color=INK2, fontsize=9)
    ax.set_title("E7 vs fixed feature sets, per outer fold", loc="left", fontsize=11, color=INK)
    style(ax, xgrid=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "e7_fold_mcrmse_delta.png")
    plt.close(fig)

    after = protected_hashes()
    if before != after:
        raise AssertionError(f"protected outputs modified: "
                             f"{[k for k in before if before.get(k) != after.get(k)][:5]}")
    (CV_REPORT_DIR / f"E7_run_check_{tag}.json").write_text(json.dumps({
        "earlier_outputs_unchanged": True, "n_protected_files": len(after),
        "chip_cache_reused_without_reextraction": True, "inner_folds_identical_to_E4": inner_same,
        "candidate_predictions_identical_to_saved": cand_equal,
        "selections_reproduced_from_saved_inner_rmse": selections_match_saved,
        "runtime_s": round(runtime, 1), "n_model_fits": res.n_model_fits}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
