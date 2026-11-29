"""Read-only inspection of the OBSCURA dataset.

Usage:
    uv run --no-project --python 3.11 --with pandas --with numpy --with tifffile \
        python -I scripts/inspect_dataset.py data/obscura [n_image_samples]

Never writes to the dataset directory; prints findings to stdout.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 100)

ROOT = Path(sys.argv[1])
N_IMG = int(sys.argv[2]) if len(sys.argv) > 2 else 80
TARGETS = ["t_ch4", "t_no2", "t_co", "t_aai", "t_firms"]
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12", "SCL", "CLDPRB"]


def h(title):
    print(f"\n{'=' * 8} {title} {'=' * 8}")


train = pd.read_csv(ROOT / "train.csv")
test = pd.read_csv(ROOT / "test.csv")
sub = pd.read_csv(ROOT / "sample_submission.csv")

h("SHAPES")
for name, df in [("train", train), ("test", test), ("sample_submission", sub)]:
    print(f"{name:18s} {df.shape}")

h("COLUMN SETS")
feat_train = [c for c in train.columns if c not in ["sample_id", "site_key", *TARGETS]]
feat_test = [c for c in test.columns if c != "sample_id"]
print("targets present in train:", [t for t in TARGETS if t in train.columns])
print("n features train:", len(feat_train), "| n features test:", len(feat_test))
print("feature lists identical & same order:", feat_train == feat_test)
print("train-only cols:", sorted(set(train.columns) - set(test.columns)))
print("sample_submission cols:", list(sub.columns))

h("DTYPES (train)")
print(train.dtypes.value_counts().to_string())
print("non-numeric columns:", list(train.select_dtypes(exclude="number").columns))

h("MISSING VALUES")
miss = pd.DataFrame({
    "train_n": train.isna().sum(),
    "train_pct": (train.isna().mean() * 100).round(1),
})
miss = miss.join(pd.DataFrame({
    "test_n": test.isna().sum(),
    "test_pct": (test.isna().mean() * 100).round(1),
}), how="left")
print(miss[(miss.train_n > 0) | (miss.test_n.fillna(0) > 0)].to_string())

h("IDS")
print("train sample_id unique:", train.sample_id.is_unique, "| test unique:", test.sample_id.is_unique)
print("train ∩ test ids:", len(set(train.sample_id) & set(test.sample_id)))
print("sample_sub ids == test ids (set):", set(sub.sample_id) == set(test.sample_id),
      "| same order:", (sub.sample_id.values == test.sample_id.values).all())
print("sample_sub values:", np.unique(sub[TARGETS].values))
print("id lengths:", train.sample_id.str.len().unique(), test.sample_id.str.len().unique())

h("SITES (site_key)")
sc = train.site_key.value_counts()
print("n sites:", sc.size)
print("rows/site:", sc.describe().round(1).to_dict())
print("top 10 sites:\n", sc.head(10).to_string())
print("sites with <10 rows:", (sc < 10).sum())

h("TARGETS")
print(train[TARGETS].describe().T.round(3).to_string())
print("\nrows with all 5 targets missing:", train[TARGETS].isna().all(axis=1).sum())
print("rows with all 5 targets present:", train[TARGETS].notna().all(axis=1).sum())
print("n targets observed per row:\n", train[TARGETS].notna().sum(axis=1).value_counts().sort_index().to_string())
print("\nmost frequent value per target (share):")
for t in TARGETS:
    vc = train[t].value_counts(normalize=True)
    print(f"  {t}: value={vc.index[0]} share={vc.iloc[0]:.3f}  n_unique={train[t].nunique()}")
print("\nskew:", train[TARGETS].skew().round(2).to_dict())
print("\ntarget correlation (pairwise complete):\n", train[TARGETS].corr().round(2).to_string())
# How much target variance is between sites vs within site?
print("\nshare of target variance explained by site mean (between-site R^2):")
for t in TARGETS:
    d = train[["site_key", t]].dropna()
    site_mean = d.groupby("site_key")[t].transform("mean")
    r2 = 1 - ((d[t] - site_mean) ** 2).sum() / ((d[t] - d[t].mean()) ** 2).sum()
    print(f"  {t}: {r2:.3f}")
print("\ntarget missingness by site: n sites where target fully missing:")
for t in TARGETS:
    print(f"  {t}: {(train.groupby('site_key')[t].apply(lambda s: s.isna().all())).sum()}")

h("FEATURES: summary (train)")
print(train[feat_train].describe().T.round(4).to_string())
const = [c for c in feat_train if train[c].nunique(dropna=True) <= 1]
print("constant features:", const)

h("FEATURES: train vs test shift (standardized mean diff)")
smd = ((test[feat_test].mean() - train[feat_train].mean()) / train[feat_train].std()).round(2)
print(smd.sort_values(key=abs, ascending=False).head(12).to_string())

h("MONTH encoding")
m = np.round(np.degrees(np.arctan2(train.month_sin, train.month_cos)) / 30) % 12
mt = np.round(np.degrees(np.arctan2(test.month_sin, test.month_cos)) / 30) % 12
print("train month-angle bins:", m.value_counts().sort_index().to_dict())
print("test  month-angle bins:", mt.value_counts().sort_index().to_dict())

h("DUPLICATES")
print("duplicate feature rows within train:", train.duplicated(subset=feat_train).sum())
print("duplicate feature rows within test:", test.duplicated(subset=feat_test).sum())
both = pd.concat([train[feat_train], test[feat_test]])
print("feature rows shared train<->test:", both.duplicated().sum() - train.duplicated(subset=feat_train).sum() - test.duplicated(subset=feat_test).sum())

h("IMAGE FILE COVERAGE")
img_dir = ROOT / "images"
img_ids = {p.stem for p in img_dir.glob("*.tif")}
print("n tif:", len(img_ids))
print("train ids missing image:", len(set(train.sample_id) - img_ids))
print("test ids missing image:", len(set(test.sample_id) - img_ids))
print("orphan images (no csv row):", len(img_ids - set(train.sample_id) - set(test.sample_id)))

h("IMAGE HEADERS (all files, no pixel read)")
shapes, dtypes, comps, npages = {}, {}, {}, {}
for p in sorted(img_dir.glob("*.tif")):
    with tifffile.TiffFile(p) as tf:
        s = tf.series[0]
        shapes[s.shape] = shapes.get(s.shape, 0) + 1
        dtypes[str(s.dtype)] = dtypes.get(str(s.dtype), 0) + 1
        c = str(tf.pages[0].compression)
        comps[c] = comps.get(c, 0) + 1
        npages[len(tf.pages)] = npages.get(len(tf.pages), 0) + 1
print("shapes:", shapes)
print("dtypes:", dtypes)
print("compression:", comps)
print("pages per file:", npages)
with tifffile.TiffFile(next(img_dir.glob("*.tif"))) as tf:
    pg = tf.pages[0]
    print("axes:", tf.series[0].axes, "| planar config:", pg.planarconfig,
          "| geotiff tags:", any(t.name.startswith(("ModelTie", "GeoKey", "ModelPixel")) for t in pg.tags.values()))
    print("tag names:", [t.name for t in pg.tags.values()])

h(f"IMAGE PIXELS (random sample of {N_IMG}, train+test)")
rng = np.random.default_rng(0)
ids = list(rng.choice(train.sample_id, N_IMG // 2, replace=False)) + list(
    rng.choice(test.sample_id, N_IMG - N_IMG // 2, replace=False))
stats, scl_vals, checks = [], {}, []
tr_idx = train.set_index("sample_id")
te_idx = test.set_index("sample_id")
for sid in ids:
    a = tifffile.imread(img_dir / f"{sid}.tif")
    if a.shape[0] == 14:  # normalise to (H, W, C)
        a = np.moveaxis(a, 0, -1)
    stats.append(np.stack([a.reshape(-1, 14).min(0), a.reshape(-1, 14).max(0),
                           a.reshape(-1, 14).mean(0), (a.reshape(-1, 14) == 0).mean(0)]))
    for v, n in zip(*np.unique(a[..., 12], return_counts=True)):
        scl_vals[int(v)] = scl_vals.get(int(v), 0) + int(n)
    row = tr_idx.loc[sid] if sid in tr_idx.index else te_idx.loc[sid]
    cld = (a[..., 13] >= 40).mean()
    b11 = a[..., 10].mean() * 1e-4
    checks.append((row.s2_cloud_frac, cld, row.b11_mean, b11))
st = np.stack(stats)  # (n, 4, 14)
band_df = pd.DataFrame({
    "min": st[:, 0].min(0), "max": st[:, 1].max(0),
    "mean_of_means": st[:, 2].mean(0).round(1), "zero_frac_mean": st[:, 3].mean(0).round(4),
}, index=BANDS)
print(band_df.to_string())
print("\nSCL class pixel shares:", {k: round(v / sum(scl_vals.values()), 4) for k, v in sorted(scl_vals.items())})
ck = np.array(checks, dtype=float)
print("\nconsistency: csv s2_cloud_frac vs chip mean(CLDPRB>=40): corr=%.3f, mean abs diff=%.4f"
      % (np.corrcoef(ck[:, 0], ck[:, 1])[0, 1], np.abs(ck[:, 0] - ck[:, 1]).mean()))
print("consistency: csv b11_mean vs chip unmasked B11 mean*1e-4: corr=%.3f, median ratio=%.3f"
      % (np.corrcoef(ck[:, 2], ck[:, 3])[0, 1], np.median(ck[:, 2] / ck[:, 3])))
print("images with fully-zero pixels in any reflectance band (nodata) share:",
      (st[:, 3, :12].max(1) > 0.01).mean().round(3))
