import numpy as np, pandas as pd
from scipy.stats import spearmanr
from obscura.data import load_tables, TARGETS, ID_COL, GROUP_COL
D = "outputs/analysis/"
tr, te, _, base = load_tables()
o = pd.read_parquet("outputs/oof/E7_selected_shrunk_cv1_oof.parquet")
w = pd.read_parquet(D + "w.parquet").set_index(ID_COL)["w"]
rows = []
for t in TARGETS:
    acc = []
    for s, g in o.groupby("seed"):
        d = g.merge(tr[[ID_COL, GROUP_COL, t, "elevation", "slope", "humidity", "wind_speed"]], on=ID_COL)
        d = d[d[t].notna()]; r = d[t] - d[f"pred_{t}"]
        site_bias = r.groupby(d[GROUP_COL]).transform("mean")
        mse = (r**2).mean(); share_bias = (site_bias**2).mean() / mse
        sb = r.groupby(d[GROUP_COL]).mean(); se = d.groupby(GROUP_COL).elevation.first()
        sw = w.loc[d[ID_COL]].groupby(d[GROUP_COL].to_numpy()).mean()
        acc.append([share_bias, spearmanr(sb, se.loc[sb.index]).statistic, spearmanr(sb, sw.loc[sb.index]).statistic,
                    float(np.average(r, weights=w.loc[d[ID_COL]])), float(r.mean())])
    a = np.mean(acc, 0)
    rows.append({"target": t, "MSE share from per-site mean residual": a[0], "spearman(site bias, elevation)": a[1],
                 "spearman(site bias, test-likeness)": a[2], "shift-weighted mean residual": a[3], "mean residual": a[4]})
print(pd.DataFrame(rows).set_index("target").round(3).to_string())
# Is the test-like-site bias predictable from features via site-grouped CV? quick check for t_no2/t_co:
# compare a site-level linear model of site bias on site features vs zero, leave-one-site-out
from sklearn.linear_model import RidgeCV
for t in ("t_no2", "t_co"):
    g = o[o.seed == 0].merge(tr[[ID_COL, GROUP_COL, t] + base], on=ID_COL); g = g[g[t].notna()]
    g["r"] = g[t] - g[f"pred_{t}"]
    S = g.groupby(GROUP_COL).agg({**{f: "mean" for f in base}, "r": "mean"}).fillna(0)
    X, yb = S[base].to_numpy(), S["r"].to_numpy(); pred = np.zeros(len(S))
    for i in range(len(S)):
        m = np.arange(len(S)) != i
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-9
        pred[i] = RidgeCV(alphas=np.logspace(-1, 4, 20)).fit((X[m]-mu)/sd, yb[m]).predict(((X[i]-mu)/sd)[None])[0]
    print(f"{t}: leave-one-site-out R^2 of predicting E7's site bias from site-mean features: {1 - ((yb-pred)**2).sum()/((yb-yb.mean())**2).sum():.3f}")
