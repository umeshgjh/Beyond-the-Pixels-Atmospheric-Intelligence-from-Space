"""Cross-fitted calibration of E7 OOF for t_no2/t_co. Read-only; prints results."""
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from obscura.data import load_tables, ID_COL, GROUP_COL
D = "outputs/analysis/"
tr, _, _, base = load_tables()
W = pd.read_parquet(D + "w.parquet").set_index(ID_COL)["w"]
oof = pd.read_parquet("outputs/oof/E7_selected_shrunk_cv1_oof.parquet")
ALPHAS = np.logspace(-1, 4, 12)

def m1(trn, tst, t):
    lr = LinearRegression().fit(trn[[f"pred_{t}"]], trn[t]); return lr.predict(tst[[f"pred_{t}"]])

def m2(trn, tst, t):
    cols = [f"pred_{t}"] + base
    Xtr, Xte = trn[cols].fillna(trn[cols].median()), tst[cols].fillna(trn[cols].median())
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    r = (trn[t] - trn[f"pred_{t}"]).to_numpy()
    # inner site-grouped choice of ridge alpha (training rows only)
    gkf = GroupKFold(n_splits=5); best, ba = np.inf, None
    for a in ALPHAS:
        e = 0.0
        for i_tr, i_va in gkf.split(Xtr, r, trn[GROUP_COL]):
            p = Ridge(alpha=a).fit(Xtr.iloc[i_tr], r[i_tr]).predict(Xtr.iloc[i_va]); e += ((r[i_va] - p) ** 2).sum()
        if e < best: best, ba = e, a
    return tst[f"pred_{t}"].to_numpy() + Ridge(alpha=ba).fit(Xtr, r).predict(Xte)

def rmse(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    return float(np.sqrt(np.sum(w * (y - p) ** 2) / np.sum(w)))

rows, fold_rows = [], []
for t in ("t_no2", "t_co"):
    for s, g in oof.groupby("seed"):
        d = g.merge(tr[[ID_COL, GROUP_COL, t] + base], on=ID_COL)
        d = d[d[t].notna()].reset_index(drop=True); w = W.loc[d[ID_COL]].to_numpy()
        preds = {"E7": d[f"pred_{t}"].to_numpy()}
        for name, fn in (("M1", m1), ("M2", m2)):
            for scheme in ("fold", "LOSO"):
                p = np.full(len(d), np.nan)
                keys = d["fold"] if scheme == "fold" else d[GROUP_COL]
                for k in keys.unique():
                    te_m = (keys == k).to_numpy()
                    p[te_m] = fn(d[~te_m], d[te_m], t)
                preds[f"{name}_{scheme}"] = p
        y = d[t].to_numpy()
        for k, p in preds.items():
            rows.append({"target": t, "seed": s, "method": k, "rmse": rmse(y, p), "rmse_shift_w": rmse(y, p, w)})
            for f in sorted(d.fold.unique()):
                m = (d.fold == f).to_numpy()
                fold_rows.append({"target": t, "seed": s, "fold": f, "method": k, "rmse": rmse(y[m], p[m])})
R = pd.DataFrame(rows); F = pd.DataFrame(fold_rows)
piv = R.pivot_table(index=["target", "method"], columns="seed", values=["rmse", "rmse_shift_w"])
print(piv.round(4).to_string())
base_f = F[F.method == "E7"].set_index(["target", "seed", "fold"]).rmse
print("\nfolds better than E7 (of 15) | mean fold delta")
for (t, m), g in F[F.method != "E7"].groupby(["target", "method"]):
    dlt = g.set_index(["target", "seed", "fold"]).rmse - base_f.loc[g.set_index(["target", "seed", "fold"]).index]
    print(f"  {t:6s} {m:9s}: {int((dlt < 0).sum()):2d}/15   {dlt.mean():+.4f}")
# acceptance rule
print("\nACCEPTANCE (both targets: better ordinary & shift-weighted on all 3 seeds, >=11/15 folds):")
for m in ("M1_fold", "M2_fold", "M1_LOSO", "M2_LOSO"):
    ok = True
    for t in ("t_no2", "t_co"):
        a = R[(R.target == t) & (R.method == m)].set_index("seed"); b = R[(R.target == t) & (R.method == "E7")].set_index("seed")
        g = F[(F.target == t) & (F.method == m)].set_index(["target", "seed", "fold"]).rmse
        better_folds = int((g - base_f.loc[g.index] < 0).sum())
        ok &= bool((a.rmse < b.rmse).all() and (a.rmse_shift_w < b.rmse_shift_w).all() and better_folds >= 11)
    print(f"  {m}: {'ACCEPT' if ok else 'REJECT'}")
