"""Masked mean column-wise RMSE (MCRMSE), the competition metric.

For each target, RMSE is computed only over rows where that target is labelled (non-NaN);
missingness in one target never affects another. The score is the mean of the per-target RMSEs.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from obscura.data import TARGETS


def _as_2d(a, name: str) -> np.ndarray:
    arr = np.asarray(a, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {arr.shape}")
    return arr


def masked_rmse_per_target(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Per-column RMSE over labelled rows.

    Returns (rmse, n_labelled), each of shape (n_targets,). A column with no labelled rows
    gets rmse = NaN and n_labelled = 0. NaN in y_true means "not measured"; NaN or inf in
    y_pred is an error (every row must be predicted).
    """
    yt, yp = _as_2d(y_true, "y_true"), _as_2d(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if not np.isfinite(yp).all():
        raise ValueError("y_pred contains NaN or inf; predict every target for every row")
    if np.isinf(yt).any():
        raise ValueError("y_true contains inf")

    mask = ~np.isnan(yt)
    n = mask.sum(axis=0)
    sq = np.where(mask, (yt - yp) ** 2, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rmse = np.sqrt(sq.sum(axis=0) / n)
    rmse[n == 0] = np.nan
    return rmse, n


def mcrmse(y_true, y_pred, *, allow_empty_targets: bool = False) -> float:
    """Masked MCRMSE: mean over targets of the per-target masked RMSE.

    If a target has no labelled rows the score is undefined; by default that raises.
    With allow_empty_targets=True such targets are dropped from the average instead.
    """
    rmse, n = masked_rmse_per_target(y_true, y_pred)
    if (n == 0).any():
        if not allow_empty_targets:
            raise ValueError(f"targets with no labelled rows at column indices {np.flatnonzero(n == 0)}")
        if (n == 0).all():
            return float("nan")
    return float(np.nanmean(rmse))


def score_frame(
    y_true: pd.DataFrame, y_pred: pd.DataFrame, targets: Sequence[str] = TARGETS
) -> pd.Series:
    """Score aligned DataFrames; returns per-target RMSE, per-target n and the MCRMSE."""
    rmse, n = masked_rmse_per_target(y_true[list(targets)], y_pred[list(targets)])
    out = {f"rmse_{t}": r for t, r in zip(targets, rmse)}
    out |= {f"n_{t}": int(k) for t, k in zip(targets, n)}
    out["mcrmse"] = float(np.nanmean(rmse)) if (n > 0).any() else float("nan")
    out["n_empty_targets"] = int((n == 0).sum())
    return pd.Series(out)
