"""Lazy chip dataset: decodes one TIFF per item (no full-dataset RAM cache), keyed by sample_id."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from obscura.data import ID_COL, TARGETS
from obscura.vision.channels import NormStats, augment, preprocess, read_chip


class TargetScaler:
    """Per-target standardisation fitted on labelled training rows only (NaN kept as NaN)."""

    def __init__(self, mean=None, std=None):
        self.mean = None if mean is None else np.asarray(mean, np.float32)
        self.std = None if std is None else np.asarray(std, np.float32)

    def fit(self, Y: np.ndarray) -> TargetScaler:
        Y = np.asarray(Y, np.float64)
        if (np.isnan(Y).all(axis=0)).any():
            raise ValueError("a target has no labelled training rows")
        self.mean = np.nanmean(Y, axis=0).astype(np.float32)
        self.std = np.maximum(np.nanstd(Y, axis=0), 1e-6).astype(np.float32)
        return self

    def transform(self, Y):
        return (np.asarray(Y, np.float32) - self.mean) / self.std

    def inverse(self, Z):
        return np.asarray(Z, np.float32) * self.std + self.mean

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


class ChipDataset(Dataset):
    """Rows = `frame` (must contain sample_id and, if labelled, the target columns).

    Each item: dict(x=float32 CHW, y=float32 (n_targets,) with NaN for missing labels,
    idx=row index). Images are located strictly as image_dir/<sample_id>.tif; every file is
    checked at construction. Augmentation is a pure function of (seed, epoch, row index), so it
    does not depend on worker count or on resuming.
    """

    def __init__(self, frame: pd.DataFrame, image_dir: Path, stats: NormStats,
                 scaler: TargetScaler | None = None, targets: Sequence[str] = TARGETS,
                 augment: bool = False, seed: int = 0, downsample: int = 1):
        if frame[ID_COL].duplicated().any():
            raise ValueError("duplicate sample_id in dataset frame")
        self.ids = frame[ID_COL].astype(str).tolist()
        self.image_dir = Path(image_dir)
        missing = [s for s in self.ids if not (self.image_dir / f"{s}.tif").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")
        self.targets = list(targets)
        if all(t in frame for t in self.targets):
            Y = frame[self.targets].to_numpy(np.float32)
            self.y = scaler.transform(Y) if scaler is not None else Y
        else:
            self.y = np.full((len(frame), len(self.targets)), np.nan, np.float32)
        self.stats, self.augment, self.seed, self.downsample = stats, augment, seed, downsample
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.ids)

    def load(self, i: int) -> np.ndarray:
        return preprocess(read_chip(self.image_dir / f"{self.ids[i]}.tif"), self.stats,
                          self.downsample)

    def __getitem__(self, i: int) -> dict:
        x = self.load(i)
        if self.augment:
            x = augment(x, np.random.default_rng([self.seed, self.epoch, i]))
        return {"x": torch.from_numpy(x), "y": torch.from_numpy(self.y[i].copy()),
                "idx": torch.tensor(i, dtype=torch.long)}
