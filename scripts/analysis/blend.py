import numpy as np, pandas as pd
from obscura.data import load_tables, TARGETS, ID_COL, GROUP_COL
D = "outputs/analysis/"
tr = load_tables()[0]
K = [ID_COL, "seed", "fold"]; P = [f"pred_{t}" for t in TARGETS]
e7 = pd.read_parquet("outputs/oof/E7_selected_shrunk_cv1_oof.parquet")
e9 = pd.read_parquet("outputs/oof/E9_mtl_cv1_oof.parquet")
# ---- key checks
for n, d in (("E7", e7), ("E9", e9)):
    print(f"{n}: rows {len(d)}, duplicate keys {d.duplicated(K).sum()}, NaN preds {d[P].isna().sum().sum()}, "
          f"rows per seed {d.groupby('seed').size().to_dict()}")
m = e7.merge(e9, on=K, how="outer", suffixes=("_e7", "_e9"), indicator=True)
print("outer-join key match:", m["_merge"].value_counts().to_dict())
assert (m["_merge"] == "both").all() and len(m) == 3 * len(tr) and set(m[ID_COL]) == set(tr[ID_COL])
same_fold = e7.set_index([ID_COL, "seed"]).fold.equals(e9.set_index([ID_COL, "seed"]).fold.loc[e7.set_index([ID_COL, "seed"]).index])
print("fold assignment identical per (sample_id, seed):", same_fold)
m = m.merge(tr[[ID_COL, GROUP_COL] + TARGETS], on=ID_COL)
w = pd.read_parquet(D + "w.parquet").set_index(ID_COL)["w"]; m["w"] = w.loc[m[ID_COL]].to_numpy()
site_w = pd.Series(w.loc[tr[ID_COL]].to_numpy(), index=tr[GROUP_COL]).groupby(level=0).mean()
testlike = set(site_w.sort_values(ascending=False).index[:16]); m["testlike"] = m[GROUP_COL].isin(testlike)

def score(g, alpha, weight=None):
    out = []
    for t in TARGETS:
        p = (1 - alpha) * g[f"pred_{t}_e7"] + alpha * g[f"pred_{t}_e9"]
        ok = g[t].notna(); e = (g.loc[ok, t] - p[ok]) ** 2
        ww = np.ones(ok.sum()) if weight is None else g.loc[ok, weight].to_numpy()
        out.append(np.sqrt(np.sum(ww * e) / np.sum(ww)))
    return out + [np.mean(out)]

alphas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 1.0]
cols = TARGETS + ["MCRMSE"]
pooled = {a: np.mean([score(g, a) for _, g in m.groupby("seed")], axis=0) for a in alphas}
print("\n== pooled OOF RMSE (mean of 3 seeds); alpha = E9 weight")
print(pd.DataFrame(pooled, index=cols).T.rename(index={0.0: "E7 (0%)", 1.0: "E9 (100%)"}).round(4).to_string())
per_seed = pd.DataFrame({a: [score(g, a)[-1] for _, g in m.groupby("seed")] for a in alphas}, index=[0, 1, 2]).T
print("\n== pooled MCRMSE per seed"); print(per_seed.round(4).to_string())
fold = {a: {(s, f): score(g, a)[-1] for (s, f), g in m.groupby(["seed", "fold"])} for a in alphas}
base = pd.Series(fold[0.0])
sw = {a: np.mean([score(g, a, "w")[-1] for _, g in m.groupby("seed")]) for a in alphas}
tl = {a: np.mean([score(g[g.testlike], a)[-1] for _, g in m.groupby("seed")]) for a in alphas}
e7_seed_sd = per_seed.loc[0.0].std(ddof=0)
print(f"\nE7 seed-to-seed SD of MCRMSE: {e7_seed_sd:.4f}")
rows = []
for a in alphas[1:-1]:
    d = pd.Series(fold[a]) - base
    rows.append({"E9 weight": a, "pooled delta": pooled[a][-1] - pooled[0.0][-1],
                 "seeds better": int((per_seed.loc[a] < per_seed.loc[0.0]).sum()),
                 "folds better": f"{int((d < 0).sum())}/15", "folds worse": f"{int((d > 0).sum())}/15",
                 "median fold delta": d.median(), "worst fold delta": d.max(), "best fold delta": d.min(),
                 "share of gain from best fold": (d.min() / d.sum()) if d.sum() < 0 else np.nan,
                 "shift-weighted delta": sw[a] - sw[0.0], "test-like-sites delta": tl[a] - tl[0.0]})
R = pd.DataFrame(rows).set_index("E9 weight")
print("\n== blend vs E7 (negative = better)"); print(R.round(4).to_string())
print("\nshift-weighted MCRMSE:", {a: round(v, 4) for a, v in sw.items()})
print("test-like 16 sites MCRMSE:", {a: round(v, 4) for a, v in tl.items()})
print("\n== per-target fold wins vs E7 (of 15)")
tw = {}
for a in alphas[1:-1]:
    r = {}
    for j, t in enumerate(TARGETS):
        d = pd.Series({k: score(g, a)[j] for k, g in m.groupby(["seed", "fold"])}) - pd.Series({k: score(g, 0.0)[j] for k, g in m.groupby(["seed", "fold"])})
        r[t] = f"{int((d < 0).sum())}/15 ({d.mean():+.4f})"
    tw[a] = r
print(pd.DataFrame(tw).T.to_string())
print("\nACCEPTANCE (all 3 seeds better, >=11/15 folds, both shift views better, gain > E7 seed SD):")
for a in alphas[1:-1]:
    r = R.loc[a]
    cons = r["seeds better"] == 3 and int(r["folds better"].split("/")[0]) >= 11 and r["shift-weighted delta"] < 0 and r["test-like-sites delta"] < 0
    mean = -r["pooled delta"] > e7_seed_sd
    print(f"  {a:.2f}: consistent={cons}, meaningful={mean} -> {'ACCEPT' if cons and mean else 'REJECT'}")
