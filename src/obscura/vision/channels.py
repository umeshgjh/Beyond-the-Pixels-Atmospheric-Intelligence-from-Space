"""Channel handling for the 14-band chips -> model input tensor (numpy only; no torch needed).

Source chip (verified in reports/dataset_inspection.md and E6): uint16 HWC (384, 384, 14)
  0..11  B1 B2 B3 B4 B5 B6 B7 B8 B8A B9 B11 B12   surface reflectance, DN * 1e-4
  12     SCL     scene classification, categorical 0..11
  13     CLDPRB  s2cloudless cloud probability 0..100
  nodata pixel = all 12 reflectance channels == 0

Model input (float32 CHW, 26 channels, all 14 source channels used, none dropped or remapped):
  0..11  reflectance, clipped to [0, REFL_CLIP], standardised with fold-local per-band mean/std;
         nodata pixels set to 0 (= the training mean after standardisation)
  12     CLDPRB / 100
  13     valid mask (1 = not nodata)
  14..25 SCL one-hot (12 classes) - SCL is categorical, so it is never fed as a number
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tifffile

from obscura.data import BANDS

N_REFL = 12
SCL_IDX, CLD_IDX = BANDS.index("SCL"), BANDS.index("CLDPRB")
N_SCL_CLASSES = 12
CHIP_SHAPE = (384, 384, 14)
REFL_SCALE = 1e-4
REFL_CLIP = 2.0          # B12 saturates ~1.53; rare outliers up to ~3.1 are clipped
IN_CHANNELS = N_REFL + 2 + N_SCL_CLASSES  # 26
CHANNEL_NAMES = ([f"refl_{b}" for b in BANDS[:N_REFL]] + ["cldprb", "valid"]
                 + [f"scl_{k}" for k in range(N_SCL_CLASSES)])
assert BANDS[:N_REFL][-2:] == ["B11", "B12"] and SCL_IDX == 12 and CLD_IDX == 13


def read_chip(path: Path) -> np.ndarray:
    a = tifffile.imread(path)
    if a.shape != CHIP_SHAPE or a.dtype != np.uint16:
        raise ValueError(f"{path.name}: unexpected chip {a.shape} {a.dtype}")
    return a


@dataclass
class NormStats:
    """Per-band reflectance mean/std (after scaling + clipping), fitted on training chips only."""
    mean: list[float]
    std: list[float]
    n_chips: int
    n_pixels: int
    fitted_on: str  # description, e.g. "seed0_fold3 inner-train"

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> NormStats:
        return cls(**json.loads(Path(path).read_text()))


def fit_norm_stats(sample_ids, image_dir: Path, n_chips: int = 256, n_pixels: int = 4096,
                   seed: int = 0, fitted_on: str = "") -> NormStats:
    """Deterministic subsample of valid pixels from `sample_ids` (training ids only!)."""
    ids = sorted(sample_ids)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(ids), size=min(n_chips, len(ids)), replace=False))
    s1 = np.zeros(N_REFL)
    s2 = np.zeros(N_REFL)
    n = 0
    for i in chosen:
        a = read_chip(Path(image_dir) / f"{ids[i]}.tif")
        refl = a[..., :N_REFL].reshape(-1, N_REFL)
        valid = ~(refl == 0).all(1)
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            continue
        take = rng.choice(idx, size=min(n_pixels, idx.size), replace=False)
        v = np.clip(refl[take].astype(np.float64) * REFL_SCALE, 0, REFL_CLIP)
        s1 += v.sum(0)
        s2 += (v ** 2).sum(0)
        n += len(take)
    if n == 0:
        raise ValueError("no valid pixels to fit normalisation")
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    return NormStats(mean.tolist(), std.tolist(), len(chosen), int(n), fitted_on)


def preprocess(a: np.ndarray, stats: NormStats, downsample: int = 1) -> np.ndarray:
    """uint16 HWC chip -> float32 CHW (IN_CHANNELS, H/downsample, W/downsample)."""
    if a.shape != CHIP_SHAPE:
        raise ValueError(f"unexpected chip shape {a.shape}")
    refl_raw = a[..., :N_REFL]
    valid = ~(refl_raw == 0).all(-1)
    refl = np.clip(refl_raw.astype(np.float32) * REFL_SCALE, 0, REFL_CLIP)
    refl = (refl - np.asarray(stats.mean, np.float32)) / np.asarray(stats.std, np.float32)
    refl[~valid] = 0.0
    cld = a[..., CLD_IDX].astype(np.float32)[..., None] / 100.0
    scl = a[..., SCL_IDX]
    if scl.max() >= N_SCL_CLASSES:
        raise ValueError(f"SCL value {scl.max()} outside 0..{N_SCL_CLASSES - 1}")
    onehot = (scl[..., None] == np.arange(N_SCL_CLASSES, dtype=scl.dtype)).astype(np.float32)
    x = np.concatenate([refl, cld, valid[..., None].astype(np.float32), onehot], axis=-1)
    if downsample > 1:
        h, w, c = x.shape
        if h % downsample or w % downsample:
            raise ValueError("downsample must divide 384")
        x = x.reshape(h // downsample, downsample, w // downsample, downsample, c).mean((1, 3))
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random dihedral transform (flips + 90-degree rotations) on CHW. Chips have no
    georeferencing and facility orientation is arbitrary, so the 8 symmetries are label-preserving."""
    k = int(rng.integers(4))
    x = np.rot90(x, k, axes=(1, 2))
    if rng.integers(2):
        x = x[:, :, ::-1]
    return np.ascontiguousarray(x)

