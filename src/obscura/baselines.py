"""Reference models for the CV framework."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TrainMeanModel:
    """Predict each target's mean over the labelled rows of the training fold.

    Missing labels are ignored per target (a NaN in t_ch4 does not drop that row from t_no2).
    Fit on the training fold only, so validation labels never leak into the constant.
    """

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame) -> TrainMeanModel:
        counts = Y.notna().sum()
        if (counts == 0).any():
            raise ValueError(f"no labelled rows for: {list(counts.index[counts == 0])}")
        self.targets_ = list(Y.columns)
        self.mean_ = Y.mean(skipna=True).to_numpy(dtype=float)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(self.mean_, (len(X), 1))


class ConstantModel:
    """Predict a fixed value for every target (0 = the documented global z-score mean)."""

    def __init__(self, value: float = 0.0, n_targets: int = 5):
        self.value, self.n_targets = value, n_targets

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame) -> ConstantModel:
        self.n_targets = Y.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full((len(X), self.n_targets), self.value, dtype=float)
