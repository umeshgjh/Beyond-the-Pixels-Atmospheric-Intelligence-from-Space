"""E6 robustness diagnostics (read-only on saved OOF files; uses outer labels only for *diagnosis*,
never for selection). Writes reports/cv/E6_robustness_cv1.json and E6_robustness_sites_cv1.csv.

    uv run python scripts/e6_robustness.py
"""

import json

import numpy as np
import pandas as pd

from obscura.chip_features import CACHE_PATH
from obscura.cv import CV_REPORT_DIR, OOF_DIR, CVResult
from obscura.data import GROUP_COL, ID_COL, load_tables
from obscura.reporting import paired_vs

TAG = "cv1"
FLOOR = -0.439


def load(n):
    return CVResult(n, "", pd.read_csv(CV_REPORT_DIR / f"{n}_{TAG}_fold_metrics.csv"),
                    pd.read_csv(CV_REPORT_DIR / f"{n}_{TAG}_pooled_metrics.csv"),
                    pd.read_parquet(OOF_DIR / f"{n}_{TAG}_oof.parquet"))


def seed_rmse(g, col, t="t_firms"):
    return g.groupby("seed").apply(lambda x: np.sqrt(((x[t] - x[col]) ** 2).mean()),
                                   include_groups=False).mean()


def main():
    tr = load_tables()[0]
    e4, d, u = load("E4_xgb_shrunk"), load("E6d_combined_shrunk"), load("E6e_combined_unmasked_shrunk")
    out = {}
    out["unmasked_vs_masked_combined"] = paired_vs(u, d).to_dict(orient="index")

    m = d.oof.merge(e4.oof, on=[ID_COL, "seed", "fold"], suffixes=("_d", "_e")).merge(
        tr[[ID_COL, GROUP_COL, "t_firms"]], on=ID_COL)
    site = tr.assign(act=tr.t_firms > FLOOR + 1e-6).groupby(GROUP_COL).agg(
        n=("act", "size"), frac_active=("act", "mean"))
    sd = pd.read_csv(CV_REPORT_DIR / f"E6_per_site_delta_E6d_combined_vs_E4_{TAG}.csv").set_index(
        GROUP_COL)
    order = sd.sse_t_firms.sort_values().index
    excl = {}
    for k in (0, 3, 5, 10):
        g = m[~m[GROUP_COL].isin(set(order[:k]))]
        a, b = seed_rmse(g, "pred_t_firms_e"), seed_rmse(g, "pred_t_firms_d")
        excl[f"exclude_top{k}"] = {"E4": a, "E6d": b, "delta": b - a}
    out["t_firms_excluding_top_gain_sites"] = excl
    fl = m.t_firms <= FLOOR + 1e-6
    out["t_firms_floor_split"] = {
        nm: {"E4": seed_rmse(m[msk], "pred_t_firms_e"), "E6d": seed_rmse(m[msk], "pred_t_firms_d")}
        for nm, msk in (("floor_rows", fl), ("above_floor_rows", ~fl))}
    by_activity = pd.cut(site.frac_active, [-0.01, 0, 0.2, 0.7, 1.0],
                         labels=["never", "<=20%", "20-70%", ">70%"])
    m["activity"] = m[GROUP_COL].map(by_activity)
    out["t_firms_by_site_activity"] = {
        str(k): {"n_sites": int((by_activity == k).sum()),
                 "E4": seed_rmse(g, "pred_t_firms_e"), "E6d": seed_rmse(g, "pred_t_firms_d")}
        for k, g in m.groupby("activity", observed=True)}

    chip = pd.read_parquet(CACHE_PATH)
    x = tr[[ID_COL, GROUP_COL, "t_firms"]].merge(chip, on=ID_COL)
    feats = ["spat_hot_largest_px", "dist_ratio_clr_max", "spat_b12bright_nregions",
             "bright_b12_nearsat_count_all", "spat_hot_nregions"]
    corr = {}
    for f in feats:
        xc = x[f] - x.groupby(GROUP_COL)[f].transform("mean")
        yc = x.t_firms - x.groupby(GROUP_COL).t_firms.transform("mean")
        sm = x.groupby(GROUP_COL)[[f, "t_firms"]].mean()
        corr[f] = {"between_site_spearman": sm[f].corr(sm.t_firms, method="spearman"),
                   "within_site_spearman": xc.corr(yc, method="spearman")}
    out["top_feature_between_within_spearman"] = corr

    (CV_REPORT_DIR / f"E6_robustness_{TAG}.json").write_text(json.dumps(out, indent=2, default=float))
    pd.concat([sd.loc[order[:15], ["t_firms", "sse_t_firms"]], site.loc[order[:15]]],
              axis=1).to_csv(CV_REPORT_DIR / f"E6_robustness_sites_{TAG}.csv")
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
