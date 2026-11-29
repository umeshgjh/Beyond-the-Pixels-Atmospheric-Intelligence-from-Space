import numpy as np, pandas as pd
from obscura.data import load_tables, TARGETS, ID_COL, GROUP_COL
D = "outputs/analysis/"
tr = load_tables()[0]; P = [f"pred_{t}" for t in TARGETS]
avg = lambda f: pd.read_parquet(f).groupby(ID_COL)[P].mean().loc[tr[ID_COL]]
a7, a9 = avg("outputs/oof/E7_selected_shrunk_cv1_oof.parquet"), avg("outputs/oof/E9_mtl_cv1_oof.parquet")
y = tr.set_index(ID_COL)[TARGETS]; w = pd.read_parquet(D + "w.parquet").set_index(ID_COL)["w"].loc[y.index].to_numpy()
site = tr.set_index(ID_COL)[GROUP_COL]
def sc(p, ww=None):
    r = []
    for t in TARGETS:
        ok = y[t].notna().to_numpy(); e = (y[t].to_numpy()[ok] - p[f"pred_{t}"].to_numpy()[ok]) ** 2
        k = np.ones(ok.sum()) if ww is None else ww[ok]; r.append(np.sqrt((k * e).sum() / k.sum()))
    return r + [np.mean(r)]
rows = {}
for a in (0, .05, .1, .15, .2, .25):
    p = (1 - a) * a7 + a * a9
    rows[a] = sc(p) + [sc(p, w)[-1]]
print("3-seed-averaged OOF (mimics the final submission pipeline):")
print(pd.DataFrame(rows, index=TARGETS + ["MCRMSE", "shift-weighted MCRMSE"]).T.round(4).to_string())
# per-site consistency at 0.20 (seed-averaged)
p = 0.8 * a7 + 0.2 * a9; d = []
for s_, idx in site.groupby(site).groups.items():
    yy = y.loc[idx]; r0, r1 = [], []
    for t in TARGETS:
        ok = yy[t].notna()
        if ok.any():
            r0.append(np.sqrt(((yy.loc[ok, t] - a7.loc[idx][f"pred_{t}"][ok]) ** 2).mean()))
            r1.append(np.sqrt(((yy.loc[ok, t] - p.loc[idx][f"pred_{t}"][ok]) ** 2).mean()))
    d.append(np.mean(r1) - np.mean(r0))
d = np.array(d); print(f"\nper-site mean-RMSE change at 20%: {int((d < 0).sum())}/81 sites better, median {np.median(d):+.4f}")
