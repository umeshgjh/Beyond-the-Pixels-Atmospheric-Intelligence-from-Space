import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
from obscura.data import load_tables, TARGETS, GROUP_COL
tr, te, _, _ = load_tables()
def month(df):  # decode the provided cyclic encoding back to its 12 positions (month-of-year only)
    a = np.degrees(np.arctan2(df.month_sin, df.month_cos)) % 360
    return (np.round(a / 30).astype(int) % 12) + 0  # 0..11 position on the circle
tr["m"], te["m"] = month(tr), month(te)
print("distinct encoded months: train", sorted(tr.m.unique()), "| test", sorted(te.m.unique()))
ct = pd.DataFrame({"train": tr.m.value_counts().sort_index(), "test": te.m.value_counts().sort_index()}).fillna(0).astype(int)
ct["train %"] = (100 * ct.train / ct.train.sum()).round(1); ct["test %"] = (100 * ct.test / ct.test.sum()).round(1)
print(ct.to_string()); chi = chi2_contingency(ct[["train", "test"]].T.values)
print(f"chi2 train vs test month mix: p = {chi.pvalue:.3g}; total variation distance {0.5*np.abs(ct['train %']-ct['test %']).sum()/100:.3f}")
s = tr.groupby(GROUP_COL).m.nunique()
print(f"distinct months per training site: median {s.median():.0f}, min {s.min()}, max {s.max()}; sites covering all 12: {(s == 12).sum()}/81")
print("\n== per-target mean and missingness by month (train)")
rows = {}
for mm, g in tr.groupby("m"):
    rows[mm] = {**{f"{t} mean": g[t].mean() for t in TARGETS}, **{f"{t} miss%": 100 * g[t].isna().mean() for t in ("t_ch4", "t_no2", "t_co")}, "n": len(g)}
print(pd.DataFrame(rows).T.round(2).to_string())
for t in ("t_ch4", "t_no2", "t_co"):
    c = pd.crosstab(tr.m, tr[t].isna()); print(f"  missingness of {t} depends on month: chi2 p = {chi2_contingency(c.values).pvalue:.2g}")
print("\n== variance explained by month (eta^2): overall, and within-site (after removing site means)")
out = {}
for t in TARGETS:
    d = tr[[GROUP_COL, "m", t]].dropna()
    y = d[t]; eta = lambda yy, gg: (yy.groupby(gg).transform("mean").var() / yy.var())
    within = y - y.groupby(d[GROUP_COL]).transform("mean")
    out[t] = {"site eta2": eta(y, d[GROUP_COL]), "month eta2 (overall)": eta(y, d.m), "month eta2 (within-site)": eta(within, d.m)}
print(pd.DataFrame(out).T.round(3).to_string())
print("\n== is seasonality shared across sites? leave-one-out within-site anomaly prediction")
print("   predict each labelled row's within-site anomaly from (a) global month means of OTHER sites, (b) its own site's same-month mean (excluding itself)")
res = {}
for t in TARGETS:
    d = tr[[GROUP_COL, "m", t]].dropna().copy()
    d["anom"] = d[t] - d.groupby(GROUP_COL)[t].transform("mean")
    pa, pb = [], []
    for i, r in d.iterrows():
        others = d[d[GROUP_COL] != r[GROUP_COL]]
        pa.append(others.loc[others.m == r.m, "anom"].mean())
        same = d[(d[GROUP_COL] == r[GROUP_COL]) & (d.m == r.m) & (d.index != i)]
        pb.append(same.anom.mean() if len(same) else np.nan)
    d["pa"], d["pb"] = pa, pb; ok = d.pb.notna()
    rm = lambda p: np.sqrt(((d.loc[ok, "anom"] - p[ok]) ** 2).mean())
    res[t] = {"no seasonality": rm(pd.Series(0.0, index=d.index)), "global seasonality (other sites)": rm(d.pa),
              "site-specific seasonality": rm(d.pb), "rows evaluated": int(ok.sum())}
print(pd.DataFrame(res).T.round(4).to_string())
imp = pd.read_csv("reports/cv/E7_importance_cv1.csv")
n = imp.groupby("target")[["seed", "fold"]].apply(lambda x: len(x.drop_duplicates()))
ms = imp[imp.feature.isin(["month_sin", "month_cos"])].groupby("target").gain_share.sum() / n
print("\nE7 selected models: gain share of month_sin+month_cos per target:", ms.round(3).to_dict())
