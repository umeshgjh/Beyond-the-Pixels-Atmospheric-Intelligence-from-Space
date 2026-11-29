import numpy as np, pandas as pd
from obscura.data import load_tables, TARGETS, ID_COL, GROUP_COL
D = "outputs/analysis/"
tr, te, _, _ = load_tables()
sub = pd.read_csv("outputs/submissions/e7_final_seeds0-1-2.csv")
oof = pd.read_parquet("outputs/oof/E7_selected_shrunk_cv1_oof.parquet").groupby(ID_COL)[[f"pred_{t}" for t in TARGETS]].mean()
oof = oof.loc[tr[ID_COL]]
print("== E7 predictions: train OOF (seed-avg) vs test submission")
rows = {}
for t in TARGETS:
    a, b = oof[f"pred_{t}"], sub[t]
    rows[t] = {"train_y_mean": tr[t].mean(), "oof_mean": a.mean(), "test_mean": b.mean(), "oof_std": a.std(), "test_std": b.std(),
               "oof_p95": a.quantile(.95), "test_p95": b.quantile(.95), "test_above_oof_max": int((b > a.max()).sum()), "test_below_oof_min": int((b < a.min()).sum())}
print(pd.DataFrame(rows).T.round(3).to_string())
# prediction vs elevation (test elevation distribution differs)
te2 = te[[ID_COL, "elevation"]].merge(sub, on=ID_COL)
print("\n== test elevation share: 0 m:", round((te.elevation == 0).mean(), 2), " train:", round((tr.elevation == 0).mean(), 2), "| test elev > train p95 (%.0f m):" % tr.elevation.quantile(.95), round((te.elevation > tr.elevation.quantile(.95)).mean(), 3))
print("mean test prediction by elevation band:"); print(te2.groupby(pd.cut(te2.elevation, [-1, 0, 200, 600, 5000]), observed=True)[TARGETS].mean().round(3).to_string())
# ---- shift-weighted OOF comparison (train labels only)
w = pd.read_parquet(D + "w.parquet").set_index(ID_COL)["w"].loc[tr[ID_COL]].to_numpy()
def load(n):
    o = pd.read_parquet(f"outputs/oof/{n}_cv1_oof.parquet"); return o
models = {"train_mean": "train_mean", "E4": "E4_xgb_shrunk", "E6d": "E6d_combined_shrunk", "E6e": "E6e_combined_unmasked_shrunk", "E7": "E7_selected_shrunk"}
y = tr.set_index(ID_COL)[TARGETS]
def wrmse(pred, weights):
    out = []
    for j, t in enumerate(TARGETS):
        m = y[t].notna().to_numpy(); e = (y[t].to_numpy()[m] - pred[m, j]) ** 2
        out.append(np.sqrt(np.sum(weights[m] * e) / np.sum(weights[m])))
    return out
res = {}
for k, n in models.items():
    o = load(n)
    per = []
    for s, g in o.groupby("seed"):
        p = g.set_index(ID_COL).loc[y.index, [f"pred_{t}" for t in TARGETS]].to_numpy()
        per.append((wrmse(p, np.ones(len(p))), wrmse(p, w)))
    uw = np.mean([a for a, _ in per], 0); ww = np.mean([b for _, b in per], 0)
    res[(k, "unweighted")] = list(uw) + [uw.mean()]; res[(k, "shift-weighted")] = list(ww) + [ww.mean()]
print("\n== OOF RMSE, unweighted vs shift-weighted (mean of 3 seeds; weights = P(test|x)/P(train|x), ESS 387)")
print(pd.DataFrame(res, index=TARGETS + ["MCRMSE"]).T.round(4).to_string())
# test-like sites: top 16 sites by mean adversarial weight (unweighted evaluation on them)
site_w = pd.Series(w, index=tr[GROUP_COL]).groupby(level=0).mean().sort_values(ascending=False)
top = set(site_w.index[:16]); mask = tr[GROUP_COL].isin(top).to_numpy()
print(f"\n== OOF on the 16 most test-like training sites ({mask.sum()} rows), unweighted")
r2 = {}
for k, n in models.items():
    o = load(n); per = []
    for s, g in o.groupby("seed"):
        p = g.set_index(ID_COL).loc[y.index, [f"pred_{t}" for t in TARGETS]].to_numpy()
        per.append(wrmse(p, mask.astype(float)))
    v = np.mean(per, 0); r2[k] = list(v) + [v.mean()]
print(pd.DataFrame(r2, index=TARGETS + ["MCRMSE"]).T.round(4).to_string())
print("test-like sites mean elevation %.0f vs all train %.0f; test %.0f" % (tr.loc[mask, "elevation"].mean(), tr.elevation.mean(), te.elevation.mean()))
