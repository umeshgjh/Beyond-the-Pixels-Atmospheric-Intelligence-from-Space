"""Per-chip summary statistics for the 14-band Sentinel-2 TIFFs (384x384, uint16, HWC)."""

from concurrent.futures import ThreadPoolExecutor  # threads: safe in notebooks and scripts (decode releases the GIL)
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .data import BANDS, IMAGE_DIR, REFLECTANCE_BANDS

CLOUD_PROB_THRESHOLD = 40  # matches the documented definition of s2_cloud_frac
CLOUDY_SCL = (3, 8, 9, 10)  # shadow, cloud medium/high, cirrus
THUMB = 16  # thumbnail side used for near-duplicate / site-similarity checks


def read_chip(sample_id: str, image_dir: Path = IMAGE_DIR) -> np.ndarray:
    a = tifffile.imread(image_dir / f"{sample_id}.tif")
    assert a.shape == (384, 384, 14), a.shape
    return a


def chip_stats(sample_id: str, image_dir: Path = IMAGE_DIR):
    a = read_chip(sample_id, image_dir)
    refl = a[..., :12].astype(np.float32) * 1e-4
    scl, cld = a[..., 12], a[..., 13]
    nodata = (a[..., :12] == 0).all(-1)
    clear = (cld < CLOUD_PROB_THRESHOLD) & ~np.isin(scl, CLOUDY_SCL) & ~nodata
    row = {
        "sample_id": sample_id,
        "nodata_frac": nodata.mean(),
        "any_zero_frac": (a[..., :12] == 0).any(-1).mean(),
        "cloudprob40_frac": (cld >= CLOUD_PROB_THRESHOLD).mean(),
        "cldprb_mean": cld.mean(),
        "clear_frac": clear.mean(),
        "saturated_frac": (a[..., :12] >= 10000).any(-1).mean(),
    }
    for k in range(12):
        row[f"scl_{k}"] = (scl == k).mean()
    for i, b in enumerate(REFLECTANCE_BANDS):
        v = refl[..., i]
        row[f"{b}_mean"] = v.mean()
        row[f"{b}_std"] = v.std()
        row[f"{b}_clear_mean"] = v[clear].mean() if clear.any() else np.nan
    # Per-chip standardized RGB-luminance thumbnail (block mean), for similarity checks only.
    lum = refl[..., 1:4].mean(-1)
    t = lum.reshape(THUMB, 384 // THUMB, THUMB, 384 // THUMB).mean((1, 3)).ravel()
    t = (t - t.mean()) / (t.std() + 1e-6)
    return row, t.astype(np.float32)


def compute_all(sample_ids, image_dir: Path = IMAGE_DIR, workers: int = 8):
    """Return (stats DataFrame, thumbnails array [n, THUMB*THUMB]) in input order."""
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(chip_stats, sample_ids, [image_dir] * len(sample_ids)))
    return pd.DataFrame([r for r, _ in out]), np.stack([t for _, t in out])


def rgb_preview(a: np.ndarray, lo: float = 2, hi: float = 98) -> np.ndarray:
    """True-colour (B4,B3,B2) preview with per-chip percentile stretch, float in [0,1]."""
    rgb = a[..., [3, 2, 1]].astype(np.float32)
    p_lo, p_hi = np.percentile(rgb, [lo, hi])
    return np.clip((rgb - p_lo) / (p_hi - p_lo + 1e-6), 0, 1)


__all__ = ["BANDS", "chip_stats", "compute_all", "read_chip", "rgb_preview"]
