import numpy as np, pandas as pd, xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from obscura.data import load_tables, ID_COL, GROUP_COL, TARGETS
from obscura.chip_features import CACHE_PATH, feature_groups
tr, te, _, base = load_tables()
chip = pd.read_parquet(CACHE_PATH); g = feature_groups([c for c in chip if c != ID_COL])
feats = list(dict.fromkeys(base + g["combined"] + g["combined_unmasked"]))
X = pd.concat([tr[[ID_COL, GROUP_COL] + base + TARGETS], te[[ID_COL] + base]], ignore_index=True).merge(chip, on=ID_COL, how="left")
is_te = np.r_[np.zeros(len(tr)), np.ones(len(te))]; ntr, nte = len(tr), len(te)
def clf(seed): return xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, min_child_weight=10, subsample=0.8, colsample_bytree=0.8, n_jobs=8, random_state=seed)
def oof_p(fs, part_seed, group_train=True):
    rng = np.random.default_rng(part_seed); sites = tr[GROUP_COL].unique().copy(); rng.shuffle(sites)
    sf = {s: i % 5 for i, s in enumerate(sites)}
    ftr = tr[GROUP_COL].map(sf).to_numpy() if group_train else rng.integers(0, 5, ntr)
    fold = np.r_[ftr, rng.integers(0, 5, nte)]; o = np.zeros(len(X))
    for k in range(5):
        m = clf(part_seed).fit(X.loc[fold != k, fs], is_te[fold != k]); o[fold == k] = m.predict_proba(X.loc[fold == k, fs])[:, 1]
    return o
print("== 1-2. domain classifier AUC (5-fold; train rows site-grouped unless noted; test rows random)")
o0 = oof_p(feats, 0)
print(f"  reconstructed, all 120 features, site-grouped train:  AUC {roc_auc_score(is_te, o0):.3f}")
print(f"  same but train rows NOT site-grouped (leaky):          AUC {roc_auc_score(is_te, oof_p(feats, 0, False)):.3f}")
nosite = [f for f in feats if f not in ("elevation", "slope")]
print(f"  without elevation/slope (site constants):               AUC {roc_auc_score(is_te, oof_p(nosite, 0)):.3f}")
# test-side memorisation bound: a classifier given ONLY test-row features vs train: within-test near-duplicates can't be grouped.
# Bound via train-only analogue: AUC of separating one random half of TRAIN SITES vs the other, with rows random vs site-grouped
lab = tr[GROUP_COL].map({s: i % 2 for i, s in enumerate(np.random.default_rng(1).permutation(tr[GROUP_COL].unique()))}).to_numpy()
def half_auc(grouped):
    rng = np.random.default_rng(2); sites = tr[GROUP_COL].unique().copy(); rng.shuffle(sites); sf = {s: i % 5 for i, s in enumerate(sites)}
    fold = tr[GROUP_COL].map(sf).to_numpy() if grouped else rng.integers(0, 5, ntr); o = np.zeros(ntr); Xt = X.iloc[:ntr]
    for k in range(5):
        m = clf(0).fit(Xt.loc[fold != k, feats], lab[fold != k]); o[fold == k] = m.predict_proba(Xt.loc[fold == k, feats])[:, 1]
    return roc_auc_score(lab, o)
print(f"  null check: two random halves of TRAIN sites, rows random-split AUC {half_auc(False):.3f} vs site-grouped {half_auc(True):.3f}")
print("    -> shows how much AUC site memorisation alone can produce when one side's sites are not grouped")

print("\n== 3. propensity -> density-ratio weights (train rows; OOF, site-grouped)")
p = np.clip(o0[:ntr], 1e-3, 1 - 1e-3); w_raw = (p / (1 - p)) * (ntr / nte)
def ess(w): return w.sum() ** 2 / (w ** 2).sum()
def conc(w):
    s = pd.Series(w, index=tr[GROUP_COL]).groupby(level=0).sum().sort_values(ascending=False); c = s.cumsum() / s.sum()
    return s.head(10).sum() / s.sum(), int((c < 0.9).sum() + 1)
print(f"  raw weights: mean {w_raw.mean():.2f}, median {np.median(w_raw):.3f}, p99 {np.quantile(w_raw,.99):.1f}, max {w_raw.max():.1f}")
print(f"  {'scheme':28s} {'ESS':>6s} {'ESS%':>6s} {'top10 sites':>11s} {'sites for 90%':>13s}")
schemes = {"raw": w_raw, "clip p99": np.minimum(w_raw, np.quantile(w_raw, .99)), "clip p95": np.minimum(w_raw, np.quantile(w_raw, .95)),
           "clip p90": np.minimum(w_raw, np.quantile(w_raw, .90)), "temper w^0.5": w_raw ** 0.5, "temper w^0.25": w_raw ** 0.25,
           "temper 0.5 + clip p99": np.minimum(w_raw ** .5, np.quantile(w_raw ** .5, .99))}
for k, w in schemes.items():
    t10, n90 = conc(w); print(f"  {k:28s} {ess(w):6.0f} {100*ess(w)/ntr:5.1f}% {100*t10:10.0f}% {n90:13d}")

print("\n== 4. stability across 5 independent site partitions + classifier seeds")
W = {}
for s in range(5):
    pp = np.clip(oof_p(feats, 100 + s)[:ntr], 1e-3, 1 - 1e-3); W[s] = (pp / (1 - pp)) * (ntr / nte)
rows = [spearmanr(W[a], W[b]).statistic for a in W for b in W if a < b]
site = {s: pd.Series(W[s], index=tr[GROUP_COL]).groupby(level=0).mean() for s in W}
srows = [spearmanr(site[a], site[b].loc[site[a].index]).statistic for a in W for b in W if a < b]
top = [set(site[s].sort_values(ascending=False).index[:10]) for s in W]
overlap = [len(top[a] & top[b]) for a in range(5) for b in range(5) if a < b]
cv_row = np.std(np.stack(list(W.values())), 0) / np.mean(np.stack(list(W.values())), 0)
print(f"  row-level Spearman between runs: min {min(rows):.3f}, median {np.median(rows):.3f}")
print(f"  site-level Spearman: min {min(srows):.3f}, median {np.median(srows):.3f}; top-10 site overlap: {min(overlap)}-{max(overlap)} of 10")
print(f"  per-row coefficient of variation of raw weight across runs: median {np.median(cv_row):.2f}, p90 {np.quantile(cv_row,.9):.2f}")
print(f"  ESS (clip p99) per run: {[round(ess(np.minimum(w, np.quantile(w,.99)))) for w in W.values()]}")

print("\n== 5. per-target labelled coverage (clip p99 / temper 0.5)")
wc, wt = schemes["clip p99"], schemes["temper w^0.5"]
for t in TARGETS:
    lab_ = tr[t].notna().to_numpy()
    sites_lab = tr.loc[lab_, GROUP_COL].nunique()
    top10 = set(pd.Series(wc, index=tr[GROUP_COL]).groupby(level=0).sum().sort_values(ascending=False).index[:10])
    n_top_lab = tr.loc[lab_ & tr[GROUP_COL].isin(top10), GROUP_COL].nunique()
    print(f"  {t:7s} labelled {lab_.sum():4d} rows/{sites_lab} sites | ESS clip {ess(wc[lab_]):5.0f} temper {ess(wt[lab_]):5.0f} | "
          f"weight share on labelled rows {wc[lab_].sum()/wc.sum():.2f} (row share {lab_.mean():.2f}) | "
          f"top-10-weight sites with labels {n_top_lab}/10 | spearman(w, labelled) {spearmanr(wc, lab_).statistic:+.3f}")

print("\n== 8a. overlap")
pt = o0[ntr:]
print(f"  test rows with OOF P(test) > 0.9: {np.mean(pt > .9):.2f}, > 0.99: {np.mean(pt > .99):.2f} (inflated by within-test-site memorisation)")
print(f"  train rows with P(test) > 0.5: {np.mean(o0[:ntr] > .5):.3f}; > 0.9: {np.mean(o0[:ntr] > .9):.3f}")
print(f"  share of clipped train weight from rows with P(test) > 0.5: {wc[o0[:ntr] > .5].sum()/wc.sum():.2f}")

print("\n== 8b. what would weighting push the model towards? target levels at the most test-like training sites")
sw = pd.Series(wc, index=tr[GROUP_COL]).groupby(level=0).sum()
for t in ("t_no2", "t_co", "t_ch4", "t_aai", "t_firms"):
    sm = tr.groupby(GROUP_COL)[t].mean(); n = tr.groupby(GROUP_COL)[t].count()
    ok = n > 0; ww = sw[ok]; v = sm[ok]
    top = ww.sort_values(ascending=False).index[:10]
    wmean = np.average(v, weights=ww)
    loo = [np.average(v.drop(s), weights=ww.drop(s)) for s in top]
    print(f"  {t:7s} weighted site-mean {wmean:+.3f} (unweighted {v.mean():+.3f}); top-10 sites positive {int((v.loc[top] > 0).sum())}/10; "
          f"leave-one-top-site-out weighted mean range {min(loo):+.3f}..{max(loo):+.3f}")
