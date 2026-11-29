# %% [markdown]
# # 01 — Exploratory data analysis (OBSCURA)
#
# Reproducible EDA. Reads the official data in `data/obscura/` read-only, caches per-chip
# statistics in `data/processed/`, writes figures to `reports/figures/`.
# No models are trained here.
#
# Run as a script (`uv run python notebooks/01_eda.py`) or as `01_eda.ipynb`
# (identical cells; needs `uv sync --extra dev` for Jupyter).

# %%
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from obscura.chips import compute_all, read_chip, rgb_preview
from obscura.data import (FIG_DIR, GROUP_COL, ID_COL, PROCESSED_DIR, REFLECTANCE_BANDS,
                          SCL_CLASSES, TARGETS, load_tables)

SEED = 0
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
FIG_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Palette (validated reference palette): categorical slots 1-2 for train/test,
# blue<->red diverging with a neutral gray midpoint for correlations.
TRAIN_C, TEST_C = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#b8282a"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
    "lines.linewidth": 2, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print(f"saved reports/figures/{name}")


# %%
train, test, sub, FEATURES = load_tables()
print(train.shape, test.shape, sub.shape, f"{len(FEATURES)} features")

# %% [markdown]
# ## 0. Per-chip statistics (cached)

# %%
stats_path = PROCESSED_DIR / "chip_stats.parquet"
thumb_path = PROCESSED_DIR / "chip_thumbs16.npy"
all_ids = pd.concat([train[ID_COL], test[ID_COL]]).tolist()
if stats_path.exists() and thumb_path.exists():
    chips = pd.read_parquet(stats_path)
    thumbs = np.load(thumb_path)
else:
    chips, thumbs = compute_all(all_ids)
    chips.to_parquet(stats_path, index=False)
    np.save(thumb_path, thumbs)
assert chips[ID_COL].tolist() == all_ids
chips["split"] = ["train"] * len(train) + ["test"] * len(test)
print(chips.shape)

# %% [markdown]
# ## 1. Targets

# %%
print(train[TARGETS].describe().T.round(3))
print("missing %:", (train[TARGETS].isna().mean() * 100).round(1).to_dict())

fig, axes = plt.subplots(1, 5, figsize=(15, 2.8))
for ax, t in zip(axes, TARGETS):
    v = train[t].dropna()
    ax.hist(v, bins=60, color=TRAIN_C, edgecolor="white", linewidth=0.4)
    ax.set_title(f"{t}  (n={len(v)}, skew={v.skew():.2f})")
    ax.axvline(v.median(), color=INK, lw=1, ls="--")
axes[0].set_ylabel("rows")
floor_share = (train.t_firms == train.t_firms.min()).mean()
axes[4].annotate(f"{floor_share:.0%} at floor\n({train.t_firms.min():.3f})", xy=(train.t_firms.min(), 0),
                 xytext=(0.45, 0.75), textcoords="axes fraction", fontsize=8, color=INK2)
fig.suptitle("Target distributions (train, z-scored; dashed = median)", y=1.04, fontsize=11)
save(fig, "01_target_distributions.png")

# %%
# Missing labels: by site, by month, vs cloud cover.
miss = train[TARGETS].isna()
site_miss = miss.groupby(train[GROUP_COL]).mean()
print("t_ch4 missing rate across sites:", site_miss.t_ch4.describe().round(2).to_dict())
print("sites with t_ch4 100% missing:", (site_miss.t_ch4 == 1).sum(), "| 0% missing:", (site_miss.t_ch4 == 0).sum())

month = (np.round(np.degrees(np.arctan2(train.month_sin, train.month_cos)) / 30) % 12).astype(int)
test_month = (np.round(np.degrees(np.arctan2(test.month_sin, test.month_cos)) / 30) % 12).astype(int)
print("t_ch4 missing rate by month-angle bin:", miss.t_ch4.groupby(month).mean().round(2).to_dict())

# Point-biserial correlation of ch4 missingness with each feature (what predicts the gap?)
mcorr = train[FEATURES].corrwith(miss.t_ch4.astype(float), method="spearman").sort_values(key=abs, ascending=False)
print("features most associated with t_ch4 missingness (spearman):\n", mcorr.head(8).round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 3.2), gridspec_kw={"width_ratios": [3, 1]})
s = site_miss.t_ch4.sort_values()
axes[0].bar(range(len(s)), s.values, color=TRAIN_C, width=0.8)
axes[0].set_xlabel(f"site (n={len(s)}, sorted)")
axes[0].set_ylabel("share of rows missing t_ch4")
axes[0].set_title("t_ch4 label missingness per site")
axes[0].set_xticks([])
m = miss.t_ch4.groupby(month).mean()
axes[1].bar(m.index, m.values, color=TRAIN_C, width=0.8)
axes[1].set_xlabel("month bin (from sin/cos)")
axes[1].set_title("…per month")
axes[1].set_xticks(range(12))
save(fig, "02_target_missingness.png")

# %%
tc = train[TARGETS].corr(method="spearman")
fig, ax = plt.subplots(figsize=(4.4, 3.6))
im = ax.imshow(tc, cmap=DIVERGING, vmin=-1, vmax=1)
ax.set_xticks(range(5), TARGETS, rotation=45, ha="right")
ax.set_yticks(range(5), TARGETS)
ax.grid(False)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{tc.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8, color=INK)
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
ax.set_title("Target correlation (pairwise complete)")
save(fig, "03_target_correlation.png")

# %% [markdown]
# ## 2. Numerical features

# %%
# Train vs test distributions + shift statistics
shift = pd.DataFrame({
    "smd": (test[FEATURES].mean() - train[FEATURES].mean()) / train[FEATURES].std(),
    "ks": [stats.ks_2samp(train[f].dropna(), test[f].dropna()).statistic for f in FEATURES],
}, index=FEATURES).round(3)
print(shift.sort_values("ks", ascending=False).head(12).to_string())

fig, axes = plt.subplots(5, 6, figsize=(16, 12))
for ax, f in zip(axes.flat, FEATURES):
    lo, hi = np.nanpercentile(pd.concat([train[f], test[f]]), [0.5, 99.5])
    bins = np.linspace(lo, hi + 1e-9, 40)
    ax.hist(train[f].dropna().clip(lo, hi), bins=bins, density=True, histtype="step", color=TRAIN_C, lw=1.6)
    ax.hist(test[f].dropna().clip(lo, hi), bins=bins, density=True, histtype="step", color=TEST_C, lw=1.6)
    ax.set_title(f"{f}  KS={shift.loc[f, 'ks']:.2f}", fontsize=8.5)
    ax.tick_params(labelsize=7)
    ax.set_yticks([])
for ax in axes.flat[len(FEATURES):]:
    ax.axis("off")
axes.flat[-1].legend(handles=[plt.Line2D([], [], color=TRAIN_C, label="train"),
                              plt.Line2D([], [], color=TEST_C, label="test")], loc="center", fontsize=11)
fig.suptitle("Feature distributions: train vs test (density; 0.5–99.5 pct clipped)", y=1.0, fontsize=12)
fig.tight_layout()
save(fig, "04_feature_distributions_train_vs_test.png")

# %%
# Possible silent imputation: dominant values per feature
dom = pd.DataFrame({
    "top_value": [train[f].mode().iloc[0] for f in FEATURES],
    "top_share_train": [train[f].value_counts(normalize=True).iloc[0] for f in FEATURES],
    "top_share_test": [test[f].value_counts(normalize=True).iloc[0] for f in FEATURES],
    "n_unique": [train[f].nunique() for f in FEATURES],
}, index=FEATURES).round(3)
print(dom.sort_values("top_share_train", ascending=False).head(10).to_string())

# %%
fc = train[FEATURES].corr(method="spearman")
# order by hierarchical clustering on 1-|rho|
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

order = leaves_list(linkage(squareform(1 - fc.abs().values, checks=False), "average"))
fco = fc.iloc[order, order]
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(fco, cmap=DIVERGING, vmin=-1, vmax=1)
ax.set_xticks(range(len(fco)), fco.columns, rotation=90, fontsize=7.5)
ax.set_yticks(range(len(fco)), fco.index, fontsize=7.5)
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman ρ")
ax.set_title("Feature correlation (train, clustered)")
save(fig, "05_feature_correlation.png")
hi_pairs = [(fc.index[i], fc.columns[j], round(fc.iat[i, j], 3)) for i in range(len(fc)) for j in range(i + 1, len(fc))
            if abs(fc.iat[i, j]) >= 0.95]
print(f"{len(hi_pairs)} feature pairs with |rho|>=0.95:", hi_pairs)

# %%
ftc = pd.DataFrame({t: train[FEATURES].corrwith(train[t], method="spearman") for t in TARGETS})
fig, ax = plt.subplots(figsize=(5, 9))
lim = np.nanmax(np.abs(ftc.values))
im = ax.imshow(ftc, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(5), TARGETS, rotation=45, ha="right")
ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7.5)
ax.grid(False)
for i in range(len(FEATURES)):
    for j in range(5):
        ax.text(j, i, f"{ftc.iat[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color=INK)
fig.colorbar(im, ax=ax, shrink=0.5, label="Spearman ρ")
ax.set_title("Feature–target correlation (row level)")
save(fig, "06_feature_target_correlation.png")
print("strongest |rho| per target:\n", ftc.abs().max().round(3).to_string())
print(ftc.abs().idxmax().to_string())

# %% [markdown]
# ## 3. Site-level variation and leakage checks

# %%
def between_site_share(df, cols, group):
    """Share of variance explained by group means (ANOVA R^2); 1 = constant within site."""
    out = {}
    for c in cols:
        d = df[[group, c]].dropna()
        gm = d.groupby(group)[c].transform("mean")
        out[c] = 1 - ((d[c] - gm) ** 2).sum() / ((d[c] - d[c].mean()) ** 2).sum()
    return pd.Series(out)


bss = between_site_share(train, FEATURES + TARGETS, GROUP_COL).sort_values()
print(bss.round(3).to_string())

fig, ax = plt.subplots(figsize=(7, 8))
colors = [TEST_C if c in TARGETS else TRAIN_C for c in bss.index]
ax.barh(bss.index, bss.values, color=colors, height=0.75)
ax.set_xlim(0, 1)
ax.set_xlabel("between-site share of variance (R² of site means)")
ax.set_title("How much of each column is a site constant?")
ax.tick_params(axis="y", labelsize=7.5)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=TRAIN_C, label="feature"),
                   plt.Rectangle((0, 0), 1, 1, color=TEST_C, label="target")], loc="lower right")
save(fig, "07_between_site_variance.png")

# %%
fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=False)
for ax, t in zip(axes, TARGETS):
    d = train[[GROUP_COL, t]].dropna()
    order_sites = d.groupby(GROUP_COL)[t].median().sort_values().index
    groups = [d.loc[d[GROUP_COL] == s, t].values for s in order_sites]
    ax.boxplot(groups, widths=0.6, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#b6d5f8", edgecolor=TRAIN_C, lw=0.8),
               medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=INK2, lw=0.8),
               capprops=dict(color=INK2, lw=0.8))
    ax.axhline(0, color=INK2, lw=0.8, ls=":")
    ax.set_ylabel(t)
    ax.set_xticks([])
axes[-1].set_xlabel("site (sorted by median, per target)")
fig.suptitle("Per-site target distributions (train)", y=1.0, fontsize=12)
fig.tight_layout()
save(fig, "08_per_site_targets.png")

# %%
# Leakage check A: row order / ID order
runs = (train[GROUP_COL] != train[GROUP_COL].shift()).sum()
print(f"train site_key runs: {runs} for {train[GROUP_COL].nunique()} sites  (== n_sites means rows are grouped by site)")
print("sample_id sorted in train:", train[ID_COL].is_monotonic_increasing, "| test:", test[ID_COL].is_monotonic_increasing)
# Do hex sample_ids carry information? (e.g. leading byte vs target)
id_num = train[ID_COL].str[:8].apply(lambda x: int(x, 16))
print("spearman(sample_id prefix, target):", {t: round(stats.spearmanr(id_num, train[t], nan_policy="omit")[0], 3) for t in TARGETS})
print("lag-1 autocorrelation of features in test row order (high => test rows grouped by site):")
print({f: round(test[f].autocorr(1), 2) for f in ["elevation", "slope", "b11_mean", "temperature"]})
print("...and in train row order:", {f: round(train[f].autocorr(1), 2) for f in ["elevation", "slope", "b11_mean", "temperature"]})

# %%
# Leakage check B: static features fingerprint sites
combo = train[["elevation", "slope"]].astype(str).agg("|".join, axis=1)
print("unique (elevation, slope) combos in train:", combo.nunique(), "for", train[GROUP_COL].nunique(), "sites")
print("rows per site whose (elevation,slope) is constant within site:",
      (train.groupby(GROUP_COL)[["elevation", "slope"]].nunique().max(axis=1) == 1).mean().round(3), "(share of sites)")
tcombo = test[["elevation", "slope"]].astype(str).agg("|".join, axis=1)
print("test (elevation,slope) combos:", tcombo.nunique(), "| overlap with train combos:", len(set(tcombo) & set(combo)))

# %%
# Leakage check C: image similarity. Nearest neighbour on 16x16 standardized luminance thumbnails.
X = thumbs / np.linalg.norm(thumbs, axis=1, keepdims=True)
S = X @ X.T
np.fill_diagonal(S, -np.inf)
ntr = len(train)
site = train[GROUP_COL].to_numpy(dtype=object)
nn_tr = S[:ntr, :ntr].argmax(1)
same_site_nn = (site[nn_tr] == site).mean()
print(f"train chips whose nearest train neighbour is from the SAME site: {same_site_nn:.3f}")
# NN similarity: train->train other site, test->train, test->test
S_tr_other = S[:ntr, :ntr].copy()
S_tr_other[site[:, None] == site[None, :]] = -np.inf
sim = {
    "train→same-site train": S[:ntr, :ntr].max(1)[site[nn_tr] == site],
    "train→other-site train": S_tr_other.max(1),
    "test→train": S[ntr:, :ntr].max(1),
    "test→test": S[ntr:, ntr:].max(1),
}
for k, v in sim.items():
    print(f"  NN cosine {k:24s} median={np.median(v):.3f}  p95={np.percentile(v, 95):.3f}  max={v.max():.3f}")
print("exact/near-duplicate test→train (cos>0.999):", (S[ntr:, :ntr].max(1) > 0.999).sum())

fig, ax = plt.subplots(figsize=(7, 3.4))
cols4 = {"train→same-site train": TRAIN_C, "train→other-site train": "#00b894", "test→train": TEST_C, "test→test": "#6a4ce2"}
bins = np.linspace(0, 1, 60)
for k, v in sim.items():
    ax.hist(v, bins=bins, density=True, histtype="step", lw=1.6, color=cols4[k], label=k)
ax.set_xlabel("nearest-neighbour cosine similarity (16×16 luminance thumbnail)")
ax.set_yticks([])
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Chip similarity: same-site chips are near-identical; test sites are unseen")
save(fig, "09_chip_nn_similarity.png")

# %% [markdown]
# ## 4. Images: examples, bands, clouds

# %%
rng = np.random.default_rng(SEED)
ex_sites = rng.choice(train[GROUP_COL].unique(), 6, replace=False)
fig, axes = plt.subplots(6, 5, figsize=(11, 13.5))
for r, s in enumerate(ex_sites):
    rows = train[train[GROUP_COL] == s].sample(4, random_state=SEED, replace=False)
    for c, sid in enumerate(rows[ID_COL]):
        a = read_chip(sid)
        axes[r, c].imshow(rgb_preview(a))
        axes[r, c].set_title(f"cloud40={(a[..., 13] >= 40).mean():.2f}", fontsize=7)
    axes[r, 4].imshow(a[..., 12], cmap="tab20", vmin=0, vmax=19, interpolation="nearest")
    axes[r, 4].set_title("SCL of last chip", fontsize=7)
    axes[r, 0].set_ylabel(f"site {r + 1}", fontsize=8)
for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
fig.suptitle("Example chips (true colour B4/B3/B2, per-chip 2–98% stretch): 6 random sites × 4 dates", y=1.0)
fig.tight_layout()
save(fig, "10_example_chips.png")

# %%
fig, axes = plt.subplots(2, 6, figsize=(16, 5.2))
for ax, b in zip(axes.flat, REFLECTANCE_BANDS):
    col = f"{b}_mean"
    hi = np.nanpercentile(chips[col], 99.5)
    bins = np.linspace(0, hi, 40)
    for sp, cc in [("train", TRAIN_C), ("test", TEST_C)]:
        ax.hist(chips.loc[chips.split == sp, col].clip(upper=hi), bins=bins, density=True, histtype="step", color=cc, lw=1.5)
    ks = stats.ks_2samp(chips.loc[chips.split == "train", col], chips.loc[chips.split == "test", col]).statistic
    ax.set_title(f"{b}  KS={ks:.2f}", fontsize=9)
    ax.set_yticks([])
    ax.tick_params(labelsize=7)
axes.flat[0].legend(handles=[plt.Line2D([], [], color=TRAIN_C, label="train"),
                             plt.Line2D([], [], color=TEST_C, label="test")], fontsize=8)
fig.suptitle("Per-chip mean surface reflectance by band (all pixels, unmasked)", y=1.0, fontsize=12)
fig.tight_layout()
save(fig, "11_band_distributions.png")

# %%
scl_cols = [f"scl_{k}" for k in range(12)]
scl_share = chips.groupby("split")[scl_cols].mean().T
scl_share.index = [f"{k}:{SCL_CLASSES[k]}" for k in range(12)]
print((scl_share * 100).round(2).to_string())
print("cloudprob40_frac:", chips.groupby("split").cloudprob40_frac.describe().round(3).to_string())
print("nodata_frac>1% share:", chips.groupby("split").nodata_frac.apply(lambda s: (s > 0.01).mean()).round(3).to_dict())
print("any-band-zero>1% share:", chips.groupby("split").any_zero_frac.apply(lambda s: (s > 0.01).mean()).round(3).to_dict())
print("clear_frac:", chips.groupby("split").clear_frac.describe().round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1.4]})
bins = np.linspace(0, 1, 41)
for sp, cc in [("train", TRAIN_C), ("test", TEST_C)]:
    axes[0].hist(chips.loc[chips.split == sp, "cloudprob40_frac"], bins=bins, density=True, histtype="step", color=cc, lw=1.6, label=sp)
axes[0].set_yscale("log")
axes[0].set_xlabel("fraction of chip pixels with CLDPRB ≥ 40")
axes[0].set_ylabel("density (log)")
axes[0].legend()
axes[0].set_title("Cloud cover per chip")
x = np.arange(12)
axes[1].bar(x - 0.2, scl_share["train"] * 100, 0.38, color=TRAIN_C, label="train")
axes[1].bar(x + 0.2, scl_share["test"] * 100, 0.38, color=TEST_C, label="test")
axes[1].set_xticks(x, scl_share.index, rotation=40, ha="right", fontsize=7.5)
axes[1].set_ylabel("% of pixels")
axes[1].legend()
axes[1].set_title("Scene classification (SCL) composition")
save(fig, "12_cloud_and_scl.png")

# %%
# Consistency of CSV features with chips (all rows), and cloud vs label availability
merged = pd.concat([train, test])[[ID_COL, "s2_cloud_frac", "b11_mean", "b12_mean"]].merge(chips, on=ID_COL)
print("corr s2_cloud_frac vs cloudprob40_frac:", round(merged.s2_cloud_frac.corr(merged.cloudprob40_frac), 4))
print("corr b11_mean vs B11_clear_mean:", round(merged.b11_mean.corr(merged.B11_clear_mean), 4),
      "| max abs diff:", round((merged.b11_mean - merged.B11_clear_mean).abs().max(), 4))
trc = train.merge(chips, on=ID_COL)
print("t_ch4 missing rate by chip cloud quartile:",
      trc.t_ch4.isna().groupby(pd.qcut(trc.cloudprob40_frac.rank(method="first"), 4, labels=False)).mean().round(3).to_dict())
# Do chip-level image stats carry target signal beyond the CSV features? (Spearman, row level)
img_feats = [f"{b}_std" for b in REFLECTANCE_BANDS] + ["scl_4", "scl_5", "scl_6", "scl_11", "clear_frac", "nodata_frac"]
itc = pd.DataFrame({t: trc[img_feats].corrwith(trc[t], method="spearman") for t in TARGETS}).round(3)
print("image-statistic vs target spearman:\n", itc.to_string())

# %%
print("EDA complete.")
