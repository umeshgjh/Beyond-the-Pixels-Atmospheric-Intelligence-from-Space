"""E6: per-chip SWIR (B11/B12) distribution, bright-pixel and spatial-concentration features.

IMPORTANT: everything here is Sentinel-2 L2A *surface reflectance* (DN x 1e-4) in the short-wave
infrared. It is not a thermal measurement. Very hot sources (e.g. gas flares) can raise SWIR
reflectance - especially B12 (2.19 um) relative to B11 (1.61 um) - but so can bright roofs, tanks,
bare soil, clouds and sensor saturation. "Hotspot candidate" below means only "a SWIR reflectance
anomaly of the kind hot sources can produce".

Chip format (verified: data/obscura/README.md, reports/dataset_inspection.md, a 300-chip check):
uint16, HWC (384, 384, 14), bands B1..B9, B11, B12, SCL, CLDPRB. Reflectance = DN * 1e-4.
B11 is index 10, B12 index 11, SCL index 12 (classes 0-11), CLDPRB index 13 (0-100).
Nodata = all 12 reflectance bands zero. B12 saturates near 15,300 DN (~1.53 reflectance).

All thresholds are fixed a priori in EXTRACTION_CONFIG (sensor/physics and the unlabelled pixel
distribution); none is tuned on targets.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

from obscura.data import BANDS, IMAGE_DIR, PROCESSED_DIR

FEATURE_VERSION = 1
B11_IDX, B12_IDX = BANDS.index("B11"), BANDS.index("B12")
SCL_IDX, CLD_IDX = BANDS.index("SCL"), BANDS.index("CLDPRB")
CHIP_SHAPE = (384, 384, 14)

EXTRACTION_CONFIG = {
    "version": FEATURE_VERSION,
    "band_index": {"B11": B11_IDX, "B12": B12_IDX, "SCL": SCL_IDX, "CLDPRB": CLD_IDX},
    "reflectance_scale": 1e-4,
    "nodata_rule": "all 12 reflectance bands == 0",
    # 'clear' = valid, CLDPRB below threshold, SCL not no-data/shadow/cloud/cirrus.
    # SCL 1 (saturated/defective) is deliberately KEPT: hot or very bright SWIR pixels may be
    # flagged that way (it never occurred in a 300-chip check, so this choice is inert in practice).
    "cloud_prob_threshold": 40,          # matches documented s2_cloud_frac definition
    "excluded_scl": [0, 3, 8, 9, 10],    # no_data, cloud shadow, cloud med, cloud high, cirrus
    "abs_thresholds": [0.4, 0.6, 0.8, 1.2],   # reflectance; chip B12 p50 ~0.19, p99 ~0.46
    "near_saturation": 1.5,              # B12 ceiling observed ~1.53
    "robust_z": [6.0, 10.0],             # (x - median) / (1.4826 * MAD), within chip
    "hotspot_b12_min": 0.8,              # SWIR-anomaly candidate: B12 >= 0.8 and ...
    "hotspot_ratio_min": 1.2,            # ... B12/B11 >= 1.2 (bulk pixel ratio p99 ~1.24)
    "ratio_b11_min": 0.01,               # B12/B11 only where B11 >= 0.01 (numerically valid)
    "bright_region_threshold": 1.2,      # B12 >= 1.2 regions for connected components
    "connectivity": 8,
    "central_window_frac": 0.5,          # facility is centred: central 50% x 50% window
    "top_frac_energy": 0.01,             # share of B12 excess carried by brightest 1% of pixels
}
CONFIG_HASH = hashlib.sha256(json.dumps(EXTRACTION_CONFIG, sort_keys=True).encode()).hexdigest()[:12]
CACHE_PATH = PROCESSED_DIR / f"chip_features_v{FEATURE_VERSION}.parquet"
CONFIG_PATH = PROCESSED_DIR / f"chip_features_v{FEATURE_VERSION}_config.json"


def read_chip(sample_id: str, image_dir: Path = IMAGE_DIR) -> np.ndarray:
    path = Path(image_dir) / f"{sample_id}.tif"
    if not path.exists():
        raise FileNotFoundError(path)
    a = tifffile.imread(path)
    if a.shape != CHIP_SHAPE or a.dtype != np.uint16:
        raise ValueError(f"{sample_id}: unexpected chip {a.shape} {a.dtype}")
    return a


def masks(a: np.ndarray, cfg: dict = EXTRACTION_CONFIG) -> tuple[np.ndarray, np.ndarray]:
    """(valid, clear) boolean masks. valid = not nodata; clear = valid & cloud/shadow-free."""
    valid = ~(a[..., :12] == 0).all(-1)
    scl, cld = a[..., SCL_IDX], a[..., CLD_IDX]
    clear = valid & (cld < cfg["cloud_prob_threshold"]) & ~np.isin(scl, cfg["excluded_scl"])
    return valid, clear


def _dist(v: np.ndarray, prefix: str) -> dict:
    keys = ["mean", "std", "min", "max", "p90", "p95", "p99", "iqr", "skew"]
    if v.size == 0:
        return {f"{prefix}_{k}": np.nan for k in keys}
    q25, q75, p90, p95, p99 = np.percentile(v, [25, 75, 90, 95, 99])
    sd = v.std()
    skew = float(np.mean(((v - v.mean()) / sd) ** 3)) if sd > 0 else 0.0
    return {f"{prefix}_mean": v.mean(), f"{prefix}_std": sd, f"{prefix}_min": v.min(),
            f"{prefix}_max": v.max(), f"{prefix}_p90": p90, f"{prefix}_p95": p95,
            f"{prefix}_p99": p99, f"{prefix}_iqr": q75 - q25, f"{prefix}_skew": skew}


def _robust_z(v: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Within-chip robust z of v, using statistics of pixels in `sel`."""
    ref = v[sel]
    if ref.size == 0:
        return np.full(v.shape, np.nan)
    med = np.median(ref)
    mad = 1.4826 * np.median(np.abs(ref - med))
    return (v - med) / max(mad, 1e-4)


def _components(mask: np.ndarray, connectivity: int) -> tuple[int, float, float]:
    """(n regions, largest region px, mean region px)."""
    structure = np.ones((3, 3)) if connectivity == 8 else None
    lab, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return 0, 0.0, 0.0
    sizes = np.bincount(lab.ravel())[1:]
    return int(n), float(sizes.max()), float(sizes.mean())


def _concentration(b12: np.ndarray, region: np.ndarray, bright: np.ndarray, cfg: dict) -> dict:
    """Spatial concentration of bright pixels and of B12 excess over the region's median."""
    h, w = b12.shape
    out = {}
    yy, xx = np.nonzero(bright)
    if yy.size:
        cy, cx = yy.mean() / (h - 1), xx.mean() / (w - 1)
        out["centroid_dist"] = float(np.hypot(cy - 0.5, cx - 0.5) / np.hypot(0.5, 0.5))
        out["dispersion"] = float(np.sqrt(((yy / (h - 1) - cy) ** 2 +
                                           (xx / (w - 1) - cx) ** 2).mean()))
        m = round(h * (1 - cfg["central_window_frac"]) / 2)
        central = np.zeros_like(bright)
        central[m:h - m, m:w - m] = True
        out["central_share"] = float((bright & central).sum() / bright.sum())
    else:
        out.update(centroid_dist=np.nan, dispersion=np.nan, central_share=np.nan)
    v = b12[region]
    if v.size:
        excess = np.clip(v - np.median(v), 0, None)
        tot = excess.sum()
        k = max(1, int(np.ceil(cfg["top_frac_energy"] * v.size)))
        out["top1pct_excess_share"] = float(np.sort(excess)[-k:].sum() / tot) if tot > 0 else 0.0
    else:
        out["top1pct_excess_share"] = np.nan
    return out


def chip_features(a: np.ndarray, cfg: dict = EXTRACTION_CONFIG) -> dict:
    """All E6 features for one chip array. Pure function of the pixels and cfg."""
    s = cfg["reflectance_scale"]
    b11 = a[..., B11_IDX].astype(np.float64) * s
    b12 = a[..., B12_IDX].astype(np.float64) * s
    valid, clear = masks(a, cfg)
    f: dict = {"px_valid_frac": valid.mean(), "px_clear_frac": clear.mean()}

    # ---- distribution statistics: clear (masked) and valid-only (unmasked comparison)
    for name, region in (("clr", clear), ("all", valid)):
        f |= _dist(b11[region], f"dist_b11_{name}")
        f |= _dist(b12[region], f"dist_b12_{name}")
        okr = region & (b11 >= cfg["ratio_b11_min"])
        r = b12[okr] / b11[okr]
        f |= {f"dist_ratio_{name}_{k}": (np.percentile(r, q) if r.size else np.nan)
              for k, q in (("p50", 50), ("p99", 99), ("max", 100))}

    # ---- bright pixels
    ratio = np.where(b11 >= cfg["ratio_b11_min"], b12 / np.maximum(b11, 1e-9), 0.0)
    hot = (b12 >= cfg["hotspot_b12_min"]) & (ratio >= cfg["hotspot_ratio_min"]) & valid
    for name, region in (("clr", clear), ("all", valid)):
        n_reg = max(int(region.sum()), 1)
        for band, v in (("b11", b11), ("b12", b12)):
            for t in cfg["abs_thresholds"]:
                f[f"bright_{band}_ge{t:g}_frac_{name}"] = ((v >= t) & region).sum() / n_reg
            z = _robust_z(v, region)
            for zt in cfg["robust_z"]:
                m = (z >= zt) & region
                f[f"bright_{band}_z{zt:g}_count_{name}"] = int(m.sum())
                f[f"bright_{band}_z{zt:g}_frac_{name}"] = m.sum() / n_reg
        f[f"bright_hot_count_{name}"] = int((hot & region).sum())
        f[f"bright_hot_frac_{name}"] = (hot & region).sum() / n_reg
        if not region.any():
            for k in list(f):
                if k.startswith("bright_") and k.endswith(f"_{name}"):
                    f[k] = np.nan
    f["bright_b12_nearsat_count_all"] = int(((b12 >= cfg["near_saturation"]) & valid).sum())
    f["bright_hot_clear_share"] = (float((hot & clear).sum() / hot.sum()) if hot.any()
                                   else np.nan)

    # ---- spatial concentration / connected regions (on valid pixels; clear share reported)
    big = (b12 >= cfg["bright_region_threshold"]) & valid
    n, mx, mn = _components(hot, cfg["connectivity"])
    f |= {"spat_hot_nregions": n, "spat_hot_largest_px": mx, "spat_hot_mean_px": mn}
    n, mx, mn = _components(big, cfg["connectivity"])
    f |= {"spat_b12bright_nregions": n, "spat_b12bright_largest_px": mx,
          "spat_b12bright_mean_px": mn}
    f |= {f"spat_b12bright_{k}": v for k, v in _concentration(b12, valid, big, cfg).items()}
    f["spat_b12bright_clear_share"] = (float((big & clear).sum() / big.sum()) if big.any()
                                       else np.nan)
    return {k: float(v) for k, v in f.items()}


def feature_groups(columns) -> dict[str, list[str]]:
    """Model feature sets (masked statistics where a masked/unmasked pair exists)."""
    cols = list(columns)
    dist = [c for c in cols if c.startswith("dist_") and "_clr_" in c]
    bright = [c for c in cols if c.startswith("bright_") and not c.endswith("_all")] + \
             ["bright_b12_nearsat_count_all"]
    spatial = [c for c in cols if c.startswith("spat_")]
    dist_unmasked = [c for c in cols if c.startswith("dist_") and "_all_" in c]
    bright_unmasked = [c for c in cols if c.startswith("bright_") and c.endswith("_all")]
    return {"dist": dist, "bright": bright, "spatial": spatial,
            "combined": dist + bright + spatial,
            "combined_unmasked": dist_unmasked + bright_unmasked + spatial}


def _one(args):
    sid, image_dir = args
    return {"sample_id": sid, **chip_features(read_chip(sid, image_dir))}


def extract(sample_ids, image_dir: Path = IMAGE_DIR, workers: int = 8) -> pd.DataFrame:
    """Features for each id, in sorted-id order (deterministic regardless of input order)."""
    ids = sorted(pd.unique(pd.Series(sample_ids)))
    if len(ids) != len(sample_ids):
        raise ValueError("duplicate sample_ids")
    missing = [s for s in ids if not (Path(image_dir) / f"{s}.tif").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(_one, [(s, image_dir) for s in ids]))
    df = pd.DataFrame(rows)
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    if df["sample_id"].duplicated().any():
        raise ValueError("duplicate sample_id in feature table")
    num = df.drop(columns="sample_id")
    if np.isinf(num.to_numpy(float)).any():
        raise ValueError("infinite feature values")
    frac = [c for c in num if c.endswith(("_frac", "_share")) or "_frac_" in c]
    v = num[frac].to_numpy(float)
    if (v[~np.isnan(v)] < -1e-12).any() or (v[~np.isnan(v)] > 1 + 1e-12).any():
        raise ValueError("fraction feature outside [0, 1]")


def load_or_extract(sample_ids, path: Path = CACHE_PATH, config_path: Path = CONFIG_PATH,
                    image_dir: Path = IMAGE_DIR, workers: int = 8) -> pd.DataFrame:
    """Load the cache if it matches the current config and covers the ids; else extract."""
    need = set(sample_ids)
    if path.exists() and config_path.exists():
        meta = json.loads(config_path.read_text())
        if meta.get("config_hash") == CONFIG_HASH:
            df = pd.read_parquet(path)
            if need <= set(df["sample_id"]):
                validate(df)
                return df
    df = extract(sorted(need), image_dir, workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    config_path.write_text(json.dumps({"config_hash": CONFIG_HASH, "config": EXTRACTION_CONFIG,
                                       "n_rows": len(df), "n_features": df.shape[1] - 1},
                                      indent=2))
    return df
