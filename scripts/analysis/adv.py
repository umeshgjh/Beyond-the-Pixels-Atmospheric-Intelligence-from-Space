import numpy as np, pandas as pd, xgboost as xgb
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from obscura.data import load_tables, ID_COL, GROUP_COL
from obscura.chip_features import CACHE_PATH, feature_groups
tr, te, _, base = load_tables()
chip = pd.read_parquet(CACHE_PATH); g = feature_groups([c for c in chip if c != ID_COL])
feats = list(dict.fromkeys(base + g["combined"] + g["combined_unmasked"]))
X = pd.concat([tr[[ID_COL, GROUP_COL] + base], te[[ID_COL] + base]], ignore_index=True).merge(chip, on=ID_COL)
X["is_test"] = np.r_[np.zeros(len(tr)), np.ones(len(te))]
rng = np.random.default_rng(0)
# folds: train rows grouped by site (5 groups of sites), test rows random
sites = tr[GROUP_COL].unique(); rng.shuffle(sites); sf = {s: i % 5 for i, s in enumerate(sites)}
fold = np.r_[tr[GROUP_COL].map(sf).to_numpy(), rng.integers(0, 5, len(te))]
oof = np.zeros(len(X)); imp = pd.Series(0.0, index=feats)
for k in range(5):
    m = xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, min_child_weight=10, subsample=0.8, colsample_bytree=0.8, n_jobs=8, random_state=0)
    m.fit(X.loc[fold != k, feats], X.is_test[fold != k]); oof[fold == k] = m.predict_proba(X.loc[fold == k, feats])[:, 1]
    imp += pd.Series(m.get_booster().get_score(importance_type="total_gain")).reindex(feats).fillna(0)
print("adversarial AUC (all E7 features): %.3f" % roc_auc_score(X.is_test, oof))
for name, fs in (("base 29", base), ("chip only", [f for f in feats if f not in base]),
                 ("base minus elevation/slope", [f for f in base if f not in ("elevation","slope")])):
    o = np.zeros(len(X))
    for k in range(5):
        m = xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, min_child_weight=10, subsample=0.8, colsample_bytree=0.8, n_jobs=8, random_state=0)
        m.fit(X.loc[fold != k, fs], X.is_test[fold != k]); o[fold == k] = m.predict_proba(X.loc[fold == k, fs])[:, 1]
    print(f"  AUC {name:28s}: {roc_auc_score(X.is_test, o):.3f}")
imp = (imp / imp.sum()).sort_values(ascending=False)
ks = {f: ks_2samp(X.loc[X.is_test==0, f].dropna(), X.loc[X.is_test==1, f].dropna()).statistic for f in feats}
smd = {f: (X.loc[X.is_test==1, f].mean()-X.loc[X.is_test==0, f].mean())/X.loc[X.is_test==0, f].std() for f in feats}
# extrapolation: share of test rows outside train [p1, p99]
ext = {f: float(((X.loc[X.is_test==1, f] < X.loc[X.is_test==0, f].quantile(.01)) | (X.loc[X.is_test==1, f] > X.loc[X.is_test==0, f].quantile(.99))).mean()) for f in feats}
top = pd.DataFrame({"adv_gain": imp, "ks": pd.Series(ks), "smd": pd.Series(smd), "test_outside_p1_p99": pd.Series(ext)}).loc[imp.index[:15]]
print(top.round(3).to_string())
print("\nlargest KS among base features:"); print(pd.Series(ks)[base].sort_values(ascending=False).head(8).round(3).to_string())
# train rows: OOF P(test) -> density-ratio weights for shift-weighted CV
p = np.clip(oof[:len(tr)], 0.01, 0.99); w = (p / (1 - p)) * (len(tr) / len(te)); w = np.minimum(w, np.quantile(w, 0.99))
w = w / w.mean(); ess = w.sum()**2 / (w**2).sum()
import os; os.makedirs("outputs/analysis", exist_ok=True)  # path change only
pd.DataFrame({ID_COL: tr[ID_COL], "w": w}).to_parquet("outputs/analysis/w.parquet")
sw = pd.Series(w, index=tr[GROUP_COL]).groupby(level=0).sum().sort_values(ascending=False)
print(f"\nweights: ESS {ess:.0f}/{len(tr)}; top-10 sites carry {sw.head(10).sum()/sw.sum():.0%} of weight; sites with weight share>1%: {(sw/sw.sum()>0.01).sum()}")
