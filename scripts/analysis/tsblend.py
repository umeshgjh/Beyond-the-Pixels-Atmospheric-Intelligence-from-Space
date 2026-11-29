import numpy as np, pandas as pd
from obscura.data import load_tables, TARGETS, ID_COL, GROUP_COL
D = "outputs/analysis/"
GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]; K = [ID_COL, "seed", "fold"]; P = [f"pred_{t}" for t in TARGETS]
tr = load_tables()[0]
e7 = pd.read_parquet("outputs/oof/E7_selected_shrunk_cv1_oof.parquet"); e9 = pd.read_parquet("outputs/oof/E9_mtl_cv1_oof.parquet")
assert not e7.duplicated(K).any() and not e9.duplicated(K).any()
m = e7.merge(e9, on=K, how="outer", suffixes=("_e7", "_e9"), indicator=True)
assert (m._merge == "both").all() and len(m) == 9654 and not m.filter(like="pred_").isna().any().any()
m = m.merge(tr[[ID_COL, GROUP_COL] + TARGETS], on=ID_COL)
w = pd.read_parquet(D + "w.parquet").set_index(ID_COL)["w"]; m["w"] = w.loc[m[ID_COL]].to_numpy()
sw = pd.Series(w.loc[tr[ID_COL]].to_numpy(), index=tr[GROUP_COL]).groupby(level=0).mean()
m["testlike"] = m[GROUP_COL].isin(set(sw.sort_values(ascending=False).index[:16]))
print("aligned rows:", len(m), "| keys unique, no missing")

def trmse(g, t, a, wcol=None):
    ok = g[t].notna().to_numpy(); p = (1 - a) * g[f"pred_{t}_e7"].to_numpy() + a * g[f"pred_{t}_e9"].to_numpy()
    e = (g[t].to_numpy()[ok] - p[ok]) ** 2; ww = np.ones(ok.sum()) if wcol is None else g[wcol].to_numpy()[ok]
    return np.sqrt((ww * e).sum() / ww.sum())

def mc(g, wts, wcol=None):
    return np.mean([trmse(g, t, wts[t], wcol) for t in TARGETS]), [trmse(g, t, wts[t], wcol) for t in TARGETS]

def choose(g_sel_list):
    """per target: weight minimising mean pooled RMSE over the selection groups; ties -> smaller."""
    out = {}
    for t in TARGETS:
        sc = [np.mean([trmse(g, t, a) for g in g_sel_list]) for a in GRID]
        best = min(sc); out[t] = GRID[next(i for i, v in enumerate(sc) if v <= best + 1e-12)]
    return out

E7W = {t: 0.0 for t in TARGETS}; G20 = {t: 0.2 for t in TARGETS}
seeds = {s: g for s, g in m.groupby("seed")}
print("\n== leave-one-seed-out: weights chosen on two seeds, scored on the held-out seed")
rows, chosen, fold_rows = [], {}, []
for h in (0, 1, 2):
    wts = choose([seeds[s] for s in seeds if s != h]); chosen[h] = wts; g = seeds[h]
    r = {"held-out seed": h}
    for name, ww in (("E7", E7W), ("global 80:20", G20), ("target-specific", wts)):
        r[name] = mc(g, ww)[0]; r[name + " shift-w"] = mc(g, ww, "w")[0]; r[name + " test-like"] = mc(g[g.testlike], ww)[0]
    rows.append(r)
    for f, gf in g.groupby("fold"):
        fold_rows.append({"seed": h, "fold": f, "E7": mc(gf, E7W)[0], "g20": mc(gf, G20)[0], "ts": mc(gf, wts)[0]})
print("chosen E9 weights per rotation:"); print(pd.DataFrame(chosen).T.rename_axis("held-out seed").to_string())
R = pd.DataFrame(rows).set_index("held-out seed")
print(R[["E7", "global 80:20", "target-specific"]].round(4).to_string())
print("\nmean over held-out seeds:")
summ = pd.DataFrame({v: [R[v].mean(), R[v + " shift-w"].mean(), R[v + " test-like"].mean()] for v in ("E7", "global 80:20", "target-specific")},
                    index=["MCRMSE", "shift-weighted MCRMSE", "16 test-like sites MCRMSE"]).T
print(summ.round(4).to_string())
# per-target RMSE on held-out seeds (mean)
pt = {}
for name, getw in (("E7", lambda h: E7W), ("global 80:20", lambda h: G20), ("target-specific", lambda h: chosen[h])):
    pt[name] = np.mean([mc(seeds[h], getw(h))[1] for h in (0, 1, 2)], axis=0)
print("\nper-target RMSE (mean over held-out seeds):"); print(pd.DataFrame(pt, index=TARGETS).T.round(4).to_string())
F = pd.DataFrame(fold_rows); d = F.ts - F.g20
print(f"\nfold-level (15 held-out-seed folds): target-specific vs 80:20 better {int((d < 0).sum())}/15, worse {int((d > 0).sum())}/15, "
      f"ties {int((d == 0).sum())}, mean {d.mean():+.4f}; vs E7 better {int(((F.ts - F.E7) < 0).sum())}/15")
seeds_better = int((R["target-specific"] < R["global 80:20"]).sum())
gain = R["global 80:20"].mean() - R["target-specific"].mean()
spread = pd.DataFrame(chosen).T.max() - pd.DataFrame(chosen).T.min()
print(f"held-out seeds better than 80:20: {seeds_better}/3 | pooled gain over 80:20: {gain:+.4f} | max weight spread per target: {spread.to_dict()}")

print("\n== supplementary: within each seed, weights chosen on 4 folds, scored on the held-out fold (site-disjoint)")
sup = []
for s, g in seeds.items():
    for f, gf in g.groupby("fold"):
        wts = choose([g[g.fold != f]])
        sup.append({"seed": s, "fold": f, **{f"w_{t}": wts[t] for t in TARGETS}, "E7": mc(gf, E7W)[0], "g20": mc(gf, G20)[0], "ts": mc(gf, wts)[0]})
S = pd.DataFrame(sup); d2 = S.ts - S.g20
print(f"vs 80:20: better {int((d2 < 0).sum())}/15, worse {int((d2 > 0).sum())}/15, mean fold delta {d2.mean():+.4f}")
print("weight choices across the 15 fold rotations (counts):")
for t in TARGETS:
    print(f"  {t:7s}", S[f"w_{t}"].value_counts().sort_index().to_dict())

ok = seeds_better == 3 and int((d < 0).sum()) >= 11 and summ.loc["target-specific", "shift-weighted MCRMSE"] < summ.loc["global 80:20", "shift-weighted MCRMSE"] \
     and summ.loc["target-specific", "16 test-like sites MCRMSE"] < summ.loc["global 80:20", "16 test-like sites MCRMSE"]
stable = bool((spread <= 0.05 + 1e-9).all()); meaningful = gain >= 0.002
print(f"\nACCEPTANCE: consistent={ok}, stable={stable}, meaningful={meaningful} -> {'ACCEPT' if ok and stable and meaningful else 'REJECT'}")
