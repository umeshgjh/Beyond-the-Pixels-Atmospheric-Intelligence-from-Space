import numpy as np, pandas as pd
from obscura.data import load_tables, TARGETS, ID_COL, GROUP_COL
D = "outputs/analysis/"
GRID = [0.0, 0.05, 0.10, 0.15, 0.20]; K = [ID_COL, "seed", "fold"]; P = [f"pred_{t}" for t in TARGETS]
tr = load_tables()[0]
src = {"e1": "E1_lgbm_all", "e7": "E7_selected_shrunk", "e9": "E9_mtl"}
dfs = {}
print("== completeness")
for k, n in src.items():
    d = pd.read_parquet(f"outputs/oof/{n}_cv1_oof.parquet")
    print(f"  {n:20s} rows {len(d)}, dup keys {d.duplicated(K).sum()}, NaN preds {int(d[P].isna().sum().sum())}, "
          f"rows/seed {d.groupby('seed').size().tolist()}, ids cover train {set(d[ID_COL]) == set(tr[ID_COL])}, "
          f"pred cols {all(c in d for c in P)}")
    dfs[k] = d.rename(columns={c: f"{c}_{k}" for c in P})
m = dfs["e7"].merge(dfs["e9"], on=K, how="outer", indicator="m79").merge(dfs["e1"], on=K, how="outer", indicator="m1")
print("  3-way outer join:", len(m), "rows | unmatched:", int((m.m79 != "both").sum() + (m.m1 != "both").sum()))
assert len(m) == 9654 and (m.m79 == "both").all() and (m.m1 == "both").all()
fa = {k: d.set_index([ID_COL, "seed"]).fold.sort_index() for k, d in dfs.items()}
print("  fold assignment identical across E1/E7/E9:", fa["e1"].equals(fa["e7"]) and fa["e7"].equals(fa["e9"]))
m = m.merge(tr[[ID_COL, GROUP_COL] + TARGETS], on=ID_COL)
print("  labelled rows per target (per seed):", {t: int(tr[t].notna().sum()) for t in TARGETS})
w = pd.read_parquet(D + "w.parquet").set_index(ID_COL)["w"]; m["w"] = w.loc[m[ID_COL]].to_numpy()
sw = pd.Series(w.loc[tr[ID_COL]].to_numpy(), index=tr[GROUP_COL]).groupby(level=0).mean()
m["testlike"] = m[GROUP_COL].isin(set(sw.sort_values(ascending=False).index[:16]))
print("  E1 vs E7 OOF prediction correlation per target:",
      {t: round(np.corrcoef(m[f"pred_{t}_e1"], m[f"pred_{t}_e7"])[0, 1], 3) for t in TARGETS})

def pred(g, t, a):
    base = 0.8 * g[f"pred_{t}_e7"].to_numpy() + 0.2 * g[f"pred_{t}_e9"].to_numpy()
    return a * g[f"pred_{t}_e1"].to_numpy() + (1 - a) * base
def per_t(g, a, wcol=None):
    out = []
    for t in TARGETS:
        ok = g[t].notna().to_numpy(); e = (g[t].to_numpy()[ok] - pred(g, t, a)[ok]) ** 2
        ww = np.ones(ok.sum()) if wcol is None else g[wcol].to_numpy()[ok]; out.append(np.sqrt((ww * e).sum() / ww.sum()))
    return out
mc = lambda g, a, wcol=None: float(np.mean(per_t(g, a, wcol)))
def choose(groups):
    sc = [np.mean([mc(g, a) for g in groups]) for a in GRID]; b = min(sc)
    return GRID[next(i for i, v in enumerate(sc) if v <= b + 1e-12)], sc

seeds = {s: g for s, g in m.groupby("seed")}
print("\n== full-OOF weight curve (reference only; NOT used for selection)")
print(pd.DataFrame({a: per_t(m, a) + [mc(m, a)] for a in GRID}, index=TARGETS + ["MCRMSE*"]).T.round(4).to_string())
print("  (*mean of per-target RMSE pooled over all 3 seeds' rows)")

print("\n== leave-one-seed-out")
rows, fr = [], []
for h in (0, 1, 2):
    a, sc = choose([seeds[s] for s in seeds if s != h]); g = seeds[h]
    rows.append({"held-out seed": h, "chosen E1 weight": a, "sel curve": [round(x, 4) for x in sc],
                 "baseline 80:20": mc(g, 0.0), "E1 ensemble": mc(g, a),
                 "base shift-w": mc(g, 0.0, "w"), "ens shift-w": mc(g, a, "w"),
                 "base test-like": mc(g[g.testlike], 0.0), "ens test-like": mc(g[g.testlike], a)})
    for f, gf in g.groupby("fold"):
        fr.append(mc(gf, a) - mc(gf, 0.0))
R = pd.DataFrame(rows).set_index("held-out seed")
print(R.round(4).to_string())
pt = pd.DataFrame({"baseline 80:20": np.mean([per_t(seeds[h], 0.0) for h in seeds], 0),
                   "E1 ensemble": np.mean([per_t(seeds[h], R.loc[h, "chosen E1 weight"]) for h in seeds], 0)}, index=TARGETS).T
print("\nper-target RMSE (mean over held-out seeds):"); print(pt.round(4).to_string())
fr = np.array(fr)
gain = R["baseline 80:20"].mean() - R["E1 ensemble"].mean()
print(f"\nfold-level (15): better {int((fr < 0).sum())}, worse {int((fr > 0).sum())}, ties {int((fr == 0).sum())}, mean {fr.mean():+.5f}")

print("\n== stricter site-disjoint: within each seed choose weight on 4 folds, score held-out fold")
sd = []
for s, g in seeds.items():
    for f, gf in g.groupby("fold"):
        a, _ = choose([g[g.fold != f]])
        sd.append({"seed": s, "fold": f, "w": a, "delta": mc(gf, a) - mc(gf, 0.0)})
S = pd.DataFrame(sd)
print(f"  better {int((S.delta < 0).sum())}/15, worse {int((S.delta > 0).sum())}/15, ties {int((S.delta == 0).sum())}, mean {S.delta.mean():+.5f}")
print("  chosen E1 weights:", S.w.value_counts().sort_index().to_dict())

crit = {
    "1 beats 80:20 on all 3 held-out seeds": bool((R["E1 ensemble"] < R["baseline 80:20"]).all()),
    "2 wins >= 11/15 folds": int((fr < 0).sum()) >= 11,
    "3 both shift views improve": bool(R["ens shift-w"].mean() < R["base shift-w"].mean() and R["ens test-like"].mean() < R["base test-like"].mean()),
    "4 pooled gain >= 0.002": gain >= 0.002,
    "5 weight stable (spread <= 0.05)": float(R["chosen E1 weight"].max() - R["chosen E1 weight"].min()) <= 0.05 + 1e-9,
    "6 site-disjoint no deterioration": S.delta.mean() <= 0,
}
print(f"\npooled gain over 80:20: {gain:+.5f}; shift-w {R['base shift-w'].mean():.4f} -> {R['ens shift-w'].mean():.4f}; "
      f"test-like {R['base test-like'].mean():.4f} -> {R['ens test-like'].mean():.4f}")
for k, v in crit.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
print("RESULT:", "ACCEPT" if all(crit.values()) else "REJECT")
