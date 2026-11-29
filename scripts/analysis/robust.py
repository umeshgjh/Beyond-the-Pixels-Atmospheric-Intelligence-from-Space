import itertools, numpy as np, pandas as pd
from scipy.stats import spearmanr
from obscura.data import load_tables, TARGETS, ID_COL, GROUP_COL
D = "outputs/analysis/"
K = [ID_COL, "seed", "fold"]; tr = load_tables()[0]
m = pd.read_parquet("outputs/oof/E7_selected_shrunk_cv1_oof.parquet").merge(
    pd.read_parquet("outputs/oof/E9_mtl_cv1_oof.parquet"), on=K, suffixes=("_e7", "_e9"), validate="one_to_one")
assert len(m) == 9654
m = m.merge(tr[[ID_COL, GROUP_COL] + TARGETS], on=ID_COL)
w = pd.read_parquet(D + "w.parquet").set_index(ID_COL)["w"]; m["w"] = w.loc[m[ID_COL]].to_numpy()
sw = pd.Series(w.loc[tr[ID_COL]].to_numpy(), index=tr[GROUP_COL]).groupby(level=0).mean()
m["testlike"] = m[GROUP_COL].isin(set(sw.sort_values(ascending=False).index[:16]))
for t in TARGETS:
    m[f"b_{t}"] = 0.8 * m[f"pred_{t}_e7"] + 0.2 * m[f"pred_{t}_e9"]
    m[f"r7_{t}"] = m[t] - m[f"pred_{t}_e7"]; m[f"r9_{t}"] = m[t] - m[f"pred_{t}_e9"]; m[f"rb_{t}"] = m[t] - m[f"b_{t}"]
    m[f"d_{t}"] = (m[f"pred_{t}_e7"] - m[f"pred_{t}_e9"]).abs()

print("== 1. residual correlation E7 vs E9")
r1 = {}
for t in TARGETS:
    g = m[m[t].notna()]
    pooled = np.mean([np.corrcoef(x[f"r7_{t}"], x[f"r9_{t}"])[0, 1] for _, x in g.groupby("seed")])
    sm = g.groupby([GROUP_COL, "seed"])[[f"r7_{t}", f"r9_{t}"]].mean()
    site_mean_corr = np.corrcoef(sm.iloc[:, 0], sm.iloc[:, 1])[0, 1]
    per_site = g.groupby(GROUP_COL).apply(lambda x: np.corrcoef(x[f"r7_{t}"], x[f"r9_{t}"])[0, 1] if len(x) >= 30 else np.nan, include_groups=False).dropna()
    r1[t] = {"row corr": pooled, "site-mean-residual corr": site_mean_corr, "within-site corr median": per_site.median(),
             "within-site corr p10": per_site.quantile(.1), "sites": len(per_site)}
print(pd.DataFrame(r1).T.round(3).to_string())

print("\n== 2. disagreement |E7-E9| vs blend error (pooled rows, labelled)")
r2 = {}
for t in TARGETS:
    g = m[m[t].notna()]; q = pd.qcut(g[f"d_{t}"], 5, labels=False)
    rm = g.groupby(q)[f"rb_{t}"].apply(lambda r: np.sqrt((r ** 2).mean()))
    gain = g.groupby(q).apply(lambda x: np.sqrt((x[f"r7_{t}"] ** 2).mean()) - np.sqrt((x[f"rb_{t}"] ** 2).mean()), include_groups=False)
    r2[t] = {"spearman(d, |blend err|)": spearmanr(g[f"d_{t}"], g[f"rb_{t}"].abs()).statistic,
             "blend RMSE Q1 (agree)": rm.iloc[0], "blend RMSE Q5 (disagree)": rm.iloc[-1],
             "E7->blend gain Q1": gain.iloc[0], "E7->blend gain Q5": gain.iloc[-1]}
print(pd.DataFrame(r2).T.round(3).to_string())

def mc(g, col_prefix="b", wcol=None):
    out = []
    for t in TARGETS:
        ok = g[t].notna().to_numpy(); e = (g[t].to_numpy()[ok] - g[f"{col_prefix}_{t}" if col_prefix != "e7" else f"pred_{t}_e7"].to_numpy()[ok]) ** 2
        ww = np.ones(ok.sum()) if wcol is None else g[wcol].to_numpy()[ok]; out.append(np.sqrt((ww * e).sum() / ww.sum()))
    return np.mean(out), out

print("\n== 3-4. site-level consistency of blend vs E7 (seeds pooled, mean per-target RMSE per site)")
rows = []
for s_, g in m.groupby(GROUP_COL):
    e7 = mc(g, "e7")[0]; b = mc(g, "b")[0]
    sse7 = sum(((g[t] - g[f"pred_{t}_e7"]) ** 2).sum() for t in TARGETS); sseb = sum(((g[t] - g[f"b_{t}"]) ** 2).sum() for t in TARGETS)
    rows.append({"site": s_, "delta": b - e7, "dsse": sseb - sse7, "testlike": g.testlike.iloc[0]})
S = pd.DataFrame(rows).set_index("site")
tot = S.dsse.sum(); top = S.dsse.sort_values()
print(f"  sites better {int((S.delta < 0).sum())}/81, worse {int((S.delta > 0).sum())}/81, median site delta {S.delta.median():+.4f}")
print(f"  share of total SSE reduction from top 5 / top 10 sites: {top.head(5).clip(upper=0).sum()/tot:.2f} / {top.head(10).clip(upper=0).sum()/tot:.2f}")
print(f"  test-like sites better: {int((S[S.testlike].delta < 0).sum())}/{int(S.testlike.sum())}")
for k in (0, 5, 10):
    ex = set(top.index[:k]); g = m[~m[GROUP_COL].isin(ex)]
    d = np.mean([mc(x, "b")[0] - mc(x, "e7")[0] for _, x in g.groupby("seed")])
    print(f"  excluding top-{k} gain sites: blend - E7 = {d:+.4f}")

print("\n== 5. systematic bias of the blend (mean residual; site-level t-stat)")
r5 = {}
for t in TARGETS:
    g = m[m[t].notna()]; sm = g.groupby(GROUP_COL)[f"rb_{t}"].mean()
    r5[t] = {"mean residual": g[f"rb_{t}"].mean(), "shift-weighted mean residual": np.average(g[f"rb_{t}"], weights=g.w),
             "per-seed mean residual": str([round(x[f"rb_{t}"].mean(), 3) for _, x in g.groupby("seed")]),
             "site-level t": sm.mean() / (sm.std() / np.sqrt(len(sm)))}
print(pd.DataFrame(r5).T.to_string())

# ---------------- 6-7: cross-fitted methods
GRID_W = [0.0, 0.1, 0.2, 0.3, 0.4]; QS = [0.5, 0.75, 0.9]
def fit_calib(trn, t):
    ok = trn[t].notna(); x, y = trn.loc[ok, f"b_{t}"], trn.loc[ok, t]
    b = np.cov(x, y)[0, 1] / x.var(); a = y.mean() - b * x.mean(); return a, b
def fit_adapt(trn, t):
    ok = trn[t].notna(); g = trn[ok]; best = (np.inf, None)
    for q in QS:
        tau = g[f"d_{t}"].quantile(q); hi = g[f"d_{t}"] > tau
        for wl, wh in itertools.product(GRID_W, GRID_W):
            ww = np.where(hi, wh, wl); p = (1 - ww) * g[f"pred_{t}_e7"] + ww * g[f"pred_{t}_e9"]
            e = np.sqrt(((g[t] - p) ** 2).mean())
            if e < best[0] - 1e-12: best = (e, (tau, wl, wh))
    return best[1]
def apply(df, method, split):
    out = df.copy()
    for key, te_m in split:
        trn, tst = df[~te_m], df[te_m]
        for t in TARGETS:
            if method == "calib":
                a, b = fit_calib(trn, t); out.loc[te_m, f"x_{t}"] = a + b * tst[f"b_{t}"]
            else:
                tau, wl, wh = fit_adapt(trn, t); ww = np.where(tst[f"d_{t}"] > tau, wh, wl)
                out.loc[te_m, f"x_{t}"] = (1 - ww) * tst[f"pred_{t}_e7"] + ww * tst[f"pred_{t}_e9"]
    return out
print("\n== 6-7. cross-fitted methods vs fixed 80:20 (rules fitted on other folds / other sites only)")
summary = {}
for method in ("calib", "adaptive"):
    for scheme in ("fold", "LOSO-site"):
        per_seed, fold_d, sw_d, tl_d = [], [], [], []
        for s, g in m.groupby("seed"):
            g = g.reset_index(drop=True)
            keys = g["fold"] if scheme == "fold" else g[GROUP_COL]
            split = [(k, (keys == k).to_numpy()) for k in keys.unique()]
            x = apply(g, method, split)
            per_seed.append(mc(x, "x")[0] - mc(x, "b")[0])
            sw_d.append(mc(x, "x", "w")[0] - mc(x, "b", "w")[0]); tl_d.append(mc(x[x.testlike], "x")[0] - mc(x[x.testlike], "b")[0])
            for f, xf in x.groupby("fold"): fold_d.append(mc(xf, "x")[0] - mc(xf, "b")[0])
        fold_d = np.array(fold_d)
        summary[(method, scheme)] = {"seed deltas": str([round(v, 4) for v in per_seed]), "mean delta": np.mean(per_seed),
                                     "seeds better": sum(v < 0 for v in per_seed), "folds better": f"{int((fold_d < 0).sum())}/15",
                                     "shift-w delta": np.mean(sw_d), "test-like delta": np.mean(tl_d)}
R = pd.DataFrame(summary).T; print(R.to_string())
print("\nACCEPTANCE (all 3 seeds, >=11/15 folds, both shift views better, gain >= 0.002):")
for k, r in R.iterrows():
    ok = r["seeds better"] == 3 and int(r["folds better"].split("/")[0]) >= 11 and r["shift-w delta"] < 0 and r["test-like delta"] < 0 and -r["mean delta"] >= 0.002
    print(f"  {k[0]:9s} {k[1]:9s}: {'ACCEPT' if ok else 'REJECT'}")
