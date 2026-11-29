"""Extract (or load cached) E6 chip features for all train + test images; write quality report.

    uv run python scripts/extract_chip_features.py

Outputs:
  data/processed/chip_features_v1.parquet        feature table keyed by sample_id
  data/processed/chip_features_v1_config.json    extraction config + hash
  reports/cv/E6_feature_descriptions.csv         one row per feature
  reports/e6_chip_feature_quality.md             quality / missingness / site-share / shift report
"""

import hashlib
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from obscura.chip_features import (
    CACHE_PATH,
    CONFIG_HASH,
    CONFIG_PATH,
    EXTRACTION_CONFIG,
    extract,
    feature_groups,
    load_or_extract,
)
from obscura.cv import CV_REPORT_DIR
from obscura.data import GROUP_COL, ID_COL, IMAGE_DIR, PROJECT_ROOT, load_tables
from obscura.reporting import md

STAT = {"mean": "mean", "std": "standard deviation", "min": "minimum", "max": "maximum",
        "p90": "90th percentile", "p95": "95th percentile", "p99": "99th percentile",
        "iqr": "interquartile range", "skew": "skewness", "p50": "median"}
REGION = {"clr": "clear pixels (valid, CLDPRB<40, SCL not 0/3/8/9/10)",
          "all": "all valid pixels (no cloud masking)"}


def describe(c: str) -> str:
    m = re.match(r"dist_(b11|b12)_(clr|all)_(\w+)", c)
    if m:
        return f"{STAT[m[3]]} of {m[1].upper()} reflectance over {REGION[m[2]]}"
    m = re.match(r"dist_ratio_(clr|all)_(\w+)", c)
    if m:
        return f"{STAT[m[2]]} of pixel B12/B11 reflectance ratio (B11>=0.01) over {REGION[m[1]]}"
    m = re.match(r"bright_(b11|b12)_ge([\d.]+)_frac_(clr|all)", c)
    if m:
        return f"fraction of {REGION[m[3]]} with {m[1].upper()} reflectance >= {m[2]}"
    m = re.match(r"bright_(b11|b12)_z(\d+)_(count|frac)_(clr|all)", c)
    if m:
        return (f"{m[3]} of {REGION[m[4]]} with within-chip robust z of {m[1].upper()} >= {m[2]} "
                "(median/MAD of the same region)")
    m = re.match(r"bright_hot_(count|frac)_(clr|all)", c)
    if m:
        return (f"{m[1]} of {REGION[m[2]]} that are SWIR-anomaly candidates (B12>=0.8 and "
                "B12/B11>=1.2); reflectance only, not temperature")
    fixed = {
        "px_valid_frac": "fraction of pixels that are not nodata",
        "px_clear_frac": "fraction of pixels that are clear",
        "bright_b12_nearsat_count_all": "count of valid pixels with B12 >= 1.5 (near the ~1.53 ceiling)",
        "bright_hot_clear_share": "share of SWIR-anomaly candidate pixels that are clear",
        "spat_hot_nregions": "number of 8-connected regions of SWIR-anomaly candidates",
        "spat_hot_largest_px": "pixel size of the largest SWIR-anomaly candidate region",
        "spat_hot_mean_px": "mean pixel size of SWIR-anomaly candidate regions",
        "spat_b12bright_nregions": "number of 8-connected regions with B12 >= 1.2",
        "spat_b12bright_largest_px": "pixel size of the largest B12 >= 1.2 region",
        "spat_b12bright_mean_px": "mean pixel size of B12 >= 1.2 regions",
        "spat_b12bright_centroid_dist": "distance of B12>=1.2 pixel centroid from chip centre (0=centre, 1=corner)",
        "spat_b12bright_dispersion": "RMS spread of B12>=1.2 pixels around their centroid (chip units)",
        "spat_b12bright_central_share": "share of B12>=1.2 pixels inside the central 50%x50% window",
        "spat_b12bright_top1pct_excess_share": "share of B12 excess over chip median carried by the brightest 1% of valid pixels",
        "spat_b12bright_clear_share": "share of B12>=1.2 pixels that are clear",
    }
    return fixed[c]


def between_site_share(x: pd.Series, g: pd.Series) -> float:
    ok = x.notna()
    x, g = x[ok], g[ok]
    if x.var() == 0 or len(x) < 3:
        return np.nan
    return float(x.groupby(g).transform("mean").var() / x.var())


def main() -> None:
    train, test, _, base_features = load_tables()
    ids = pd.concat([train[ID_COL], test[ID_COL]])
    assert not ids.duplicated().any()
    feats = load_or_extract(ids.tolist())
    feats = feats[feats[ID_COL].isin(set(ids))].sort_values(ID_COL).reset_index(drop=True)
    cols = [c for c in feats if c != ID_COL]
    groups = feature_groups(cols)

    # determinism: re-extract a fixed subset and compare bit-for-bit with the cache
    sub = sorted(ids)[::150]
    again = extract(sub)
    cached = feats.set_index(ID_COL).loc[sub].reset_index()
    deterministic = again.equals(cached[again.columns])

    # alignment and validity
    tr = train[[ID_COL, GROUP_COL, "b11_mean", "b12_mean"]].merge(feats, on=ID_COL,
                                                                  validate="one_to_one")
    te = test[[ID_COL]].merge(feats, on=ID_COL, validate="one_to_one")
    assert len(tr) == len(train) and len(te) == len(test)
    n_img_missing = sum(not (IMAGE_DIR / f"{s}.tif").exists() for s in ids)

    # consistency with dataset-provided cloud-masked means
    cons = {}
    for b in ("b11", "b12"):
        ok = tr[f"{b}_mean"].notna() & tr[f"dist_{b}_clr_mean"].notna()
        cons[b] = {"pearson_r": float(np.corrcoef(tr.loc[ok, f"{b}_mean"],
                                                  tr.loc[ok, f"dist_{b}_clr_mean"])[0, 1]),
                   "median_abs_diff": float((tr.loc[ok, f"{b}_mean"] -
                                             tr.loc[ok, f"dist_{b}_clr_mean"]).abs().median())}

    # per-feature quality table
    group_of = {c: g for g in ("dist", "bright", "spatial") for c in groups[g]}
    rows = []
    for c in cols:
        rows.append({
            "feature": c, "group": group_of.get(c, "unmasked-comparison" if c.endswith("_all")
                                                 or "_all_" in c else "meta"),
            "in_model_sets": ",".join(k for k, v in groups.items() if c in v),
            "missing_train": int(tr[c].isna().sum()), "missing_test": int(te[c].isna().sum()),
            "n_unique_train": int(tr[c].nunique()),
            "frac_zero_train": float((tr[c] == 0).mean()),
            "between_site_share": between_site_share(tr[c], tr[GROUP_COL]),
            "ks_train_test": float(ks_2samp(tr[c].dropna(), te[c].dropna()).statistic),
            "description": describe(c),
        })
    q = pd.DataFrame(rows)
    q.to_csv(CV_REPORT_DIR / "E6_feature_descriptions.csv", index=False)

    # masked vs unmasked: how much does masking move each distribution stat?
    mvu = []
    for c in [c for c in cols if c.startswith("dist_") and "_clr_" in c]:
        u = c.replace("_clr_", "_all_")
        ok = feats[c].notna() & feats[u].notna()
        mvu.append({"stat": c.replace("_clr", ""),
                    "corr_masked_unmasked": float(np.corrcoef(feats.loc[ok, c],
                                                              feats.loc[ok, u])[0, 1]),
                    "median_abs_diff": float((feats.loc[ok, c] - feats.loc[ok, u]).abs().median())})
    mvu = pd.DataFrame(mvu).set_index("stat")

    file_hash = hashlib.sha256(CACHE_PATH.read_bytes()).hexdigest()[:16]
    meta = json.loads(CONFIG_PATH.read_text())
    summary = {
        "n_rows": len(feats), "n_train": len(tr), "n_test": len(te),
        "n_features_total": len(cols), "group_sizes": {k: len(v) for k, v in groups.items()},
        "duplicate_ids": int(feats[ID_COL].duplicated().sum()), "missing_images": n_img_missing,
        "infinite_values": int(np.isinf(feats[cols].to_numpy(float)).sum()),
        "deterministic_reextract_subset": bool(deterministic), "n_reextracted": len(sub),
        "config_hash": CONFIG_HASH, "cache_sha256_16": file_hash,
        "consistency_with_csv_means": cons,
    }
    (CV_REPORT_DIR / "E6_feature_extraction_summary.json").write_text(
        json.dumps(summary, indent=2))

    model_q = q[q.in_model_sets != ""].copy()
    lines = [
        "# E6 chip feature quality report\n",
        (f"*Generated by `scripts/extract_chip_features.py`. Cache: `{CACHE_PATH.relative_to(PROJECT_ROOT)}` "
        f"(config hash `{CONFIG_HASH}`, file sha256 `{file_hash}`).*\n"),
        ("**All features are Sentinel-2 SWIR surface reflectance statistics, not thermal "
        "measurements.** 'SWIR-anomaly candidate' = B12 >= 0.8 and B12/B11 >= 1.2, a reflectance "
        "pattern hot sources *can* produce, as can bright surfaces and saturation.\n"),
        "## Integrity\n",
        md(pd.Series({k: v for k, v in summary.items() if not isinstance(v, dict)},
                     dtype=object).to_frame("value")),
        "\n## Consistency with dataset-provided cloud-masked means\n",
        ("Our clear-pixel B11/B12 means vs the CSV `b11_mean`/`b12_mean` (which the dataset docs "
        "describe as cloud-masked chip means):\n"),
        md(pd.DataFrame(cons).T),
        "\n## Extraction configuration\n", "```json",
        json.dumps(EXTRACTION_CONFIG, indent=2), "```",
        "\n## Missingness and validity of model features\n",
        (f"Rows with any missing model feature: train "
        f"{int(tr[model_q.feature].isna().any(axis=1).sum())}, test "
        f"{int(te[model_q.feature].isna().any(axis=1).sum())}. Missing = no clear pixels "
        "(masked stats) or no bright pixels (centroid/dispersion/central/clear shares: "
        "undefined when the region is empty). XGBoost handles NaN natively; nothing is imputed.\n"),
        md(model_q.set_index("feature")[["group", "missing_train", "missing_test",
                                         "n_unique_train", "frac_zero_train",
                                         "between_site_share", "ks_train_test"]], ".3f"),
        "\n## Masked vs unmasked distribution statistics\n", md(mvu, ".3f"),
        "\n## Group summary: between-site variance share (site fingerprint risk)\n",
        md(q.groupby("group")[["between_site_share", "ks_train_test"]].median(), ".3f"),
        (f"\nMeta (`px_valid_frac`, `px_clear_frac`) are recorded but not used as model features "
        f"(`s2_cloud_frac` is already among the {len(base_features)} base features).\n"),
    ]
    (PROJECT_ROOT / "reports" / "e6_chip_feature_quality.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    print(md(q.groupby("group")[["between_site_share", "ks_train_test"]].median(), ".3f"))
    print(meta["config_hash"])


if __name__ == "__main__":
    main()
