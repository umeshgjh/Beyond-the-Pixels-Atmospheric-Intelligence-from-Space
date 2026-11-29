"""E4: per-target shrinkage toward the training mean, with alpha chosen by nested site-grouped CV.

    pred = train_mean + alpha * (model_pred - train_mean)

Leakage guarantee by construction: `fit_nested_shrinkage` receives only the outer *training*
partition (features, targets, site keys). Inner folds, inner OOF predictions, the alpha choice,
the training means and the refit model are all derived from that partition. Outer validation
rows are only ever passed to `predict`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from obscura.cv import CVResult, assemble_cv_result, fold_col, iter_splits, make_folds
from obscura.data import GROUP_COL, ID_COL, TARGETS
from obscura.models import check_features

ALPHA_GRID = np.round(np.linspace(0.0, 1.0, 21), 2)  # 0.00, 0.05, ..., 1.00
N_INNER = 5


def shrink(pred: np.ndarray, mean, alpha) -> np.ndarray:
    """mean + alpha * (pred - mean); broadcasts over rows (mean/alpha per column or per row)."""
    mean, alpha = np.asarray(mean, float), np.asarray(alpha, float)
    return mean + alpha * (np.asarray(pred, float) - mean)


def labelled_mean(Y: pd.DataFrame) -> np.ndarray:
    """Per-target mean over labelled rows only (NaN = missing label)."""
    n = Y.notna().sum()
    if (n == 0).any():
        raise ValueError(f"no labelled rows for {list(n.index[n == 0])}")
    return Y.mean(skipna=True).to_numpy(float)


def alpha_curve(y: np.ndarray, pred: np.ndarray, mean: np.ndarray,
                grid: np.ndarray = ALPHA_GRID) -> np.ndarray:
    """Masked RMSE for each alpha (rows) and target (cols).

    `mean` is per-row, per-target (shape like y): each inner OOF row is shrunk toward the mean
    of the inner training fold whose model produced it. Rows with missing y are ignored for that
    target only.
    """
    y, pred, mean = (np.asarray(a, float) for a in (y, pred, mean))
    mask = ~np.isnan(y)
    n = mask.sum(axis=0)
    if (n == 0).any():
        raise ValueError("a target has no labelled inner OOF rows")
    out = np.empty((len(grid), y.shape[1]))
    for i, a in enumerate(grid):
        err = np.where(mask, (y - shrink(pred, mean, a)) ** 2, 0.0)
        out[i] = np.sqrt(err.sum(axis=0) / n)
    return out


def select_alpha(curve: np.ndarray, grid: np.ndarray = ALPHA_GRID) -> np.ndarray:
    """Alpha minimising RMSE per target. Ties (within 1e-12) go to the smaller alpha
    (more shrinkage = the more conservative choice)."""
    best = curve.min(axis=0, keepdims=True)
    return np.array([grid[np.flatnonzero(curve[:, j] <= best[0, j] + 1e-12)[0]]
                     for j in range(curve.shape[1])])


def inner_seed(seed: int, outer_fold: int) -> int:
    """Deterministic, distinct GroupKFold seed for each (outer seed, outer fold)."""
    return 1000 * seed + outer_fold


@dataclass
class NestedShrinkFit:
    model: object               # refit on the full outer training partition
    mean: np.ndarray            # labelled mean per target, full outer training partition
    alpha: np.ndarray           # selected per target
    curve: np.ndarray           # inner RMSE, shape (len(grid), n_targets)
    inner_folds: pd.DataFrame   # sample_id, site_key, inner fold
    n_inner_labelled: np.ndarray

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(X), float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return shrink(self.predict_raw(X), self.mean, self.alpha)


def fit_nested_shrinkage(
    part: pd.DataFrame,
    features: Sequence[str],
    make_model: Callable[[], object],
    inner_random_state: int,
    n_inner: int = N_INNER,
    grid: np.ndarray = ALPHA_GRID,
    targets: Sequence[str] = TARGETS,
) -> NestedShrinkFit:
    """Choose per-target alpha on inner site-grouped OOF predictions of `part`, then refit.

    `part` must be the outer training partition only (sample_id, site_key, features, targets).
    """
    check_features(features)
    part = part.reset_index(drop=True)
    X, Y = part[list(features)], part[list(targets)]
    inner = make_folds(part, n_inner, [inner_random_state])

    oof = np.full((len(part), len(targets)), np.nan)
    row_mean = np.full_like(oof, np.nan)
    for _, tr, va in iter_splits(inner, inner_random_state, part[ID_COL]):
        m = make_model().fit(X.iloc[tr], Y.iloc[tr])
        oof[va] = m.predict(X.iloc[va])
        row_mean[va] = labelled_mean(Y.iloc[tr])
    assert np.isfinite(oof).all() and np.isfinite(row_mean).all()

    y = Y.to_numpy(float)
    curve = alpha_curve(y, oof, row_mean, grid)
    alpha = select_alpha(curve, grid)
    model = make_model().fit(X, Y)
    inner = inner.rename(columns={fold_col(inner_random_state): "inner_fold"})
    return NestedShrinkFit(model, labelled_mean(Y), alpha, curve, inner,
                           (~np.isnan(y)).sum(axis=0))


@dataclass
class NestedResult:
    raw: CVResult
    shrunk: CVResult
    alphas: pd.DataFrame        # seed, fold, target, alpha, inner RMSE at alpha / at 0 / at 1, mean
    curves: pd.DataFrame        # seed, fold, target, alpha, inner_rmse
    inner_folds: pd.DataFrame   # seed, fold, sample_id, site_key, inner_fold
    importance: pd.DataFrame | None = None  # outer refit model gain share, if available


def nested_shrinkage_cv(
    model_factory: Callable[[int], object],
    train: pd.DataFrame,
    features: Sequence[str],
    folds: pd.DataFrame,
    seeds: Sequence[int],
    name: str = "E4",
    n_inner: int = N_INNER,
    grid: np.ndarray = ALPHA_GRID,
    targets: Sequence[str] = TARGETS,
) -> NestedResult:
    """Outer CV on the saved folds; inside each outer training partition, nested alpha selection.

    `model_factory(seed)` returns a fresh, unfitted model (same contract as cross_validate with
    seeded_factory=True); it is called once per inner fold and once for the outer refit.
    """
    check_features(features)
    train = train.reset_index(drop=True)
    cols = [ID_COL, GROUP_COL, *features, *targets]
    raw_preds, shr_preds = {}, {}
    alpha_rows, curve_rows, inner_parts, imp_parts = [], [], [], []

    for seed in seeds:
        raw = np.full((len(train), len(targets)), np.nan)
        shr = np.full_like(raw, np.nan)
        fold_of = np.full(len(train), -1)
        for k, tr, va in iter_splits(folds, seed, train[ID_COL]):
            fit = fit_nested_shrinkage(train.iloc[tr][cols], features, lambda s=seed: model_factory(s),
                                       inner_seed(seed, k), n_inner, grid, targets)
            Xva = train.iloc[va][list(features)]
            raw[va], shr[va], fold_of[va] = fit.predict_raw(Xva), fit.predict(Xva), k

            for j, t in enumerate(targets):
                i_sel = int(np.flatnonzero(grid == fit.alpha[j])[0])
                alpha_rows.append({
                    "seed": seed, "fold": k, "target": t, "alpha": float(fit.alpha[j]),
                    "inner_rmse_selected": fit.curve[i_sel, j],
                    "inner_rmse_alpha0": fit.curve[0, j], "inner_rmse_alpha1": fit.curve[-1, j],
                    "train_mean": fit.mean[j], "n_inner_labelled": int(fit.n_inner_labelled[j]),
                })
                curve_rows += [{"seed": seed, "fold": k, "target": t, "alpha": float(a),
                                "inner_rmse": fit.curve[i, j]} for i, a in enumerate(grid)]
            inner_parts.append(fit.inner_folds.assign(seed=seed, fold=k))
            if hasattr(fit.model, "feature_importance"):
                imp = fit.model.feature_importance().rename_axis("feature").reset_index()
                imp_parts.append(imp.assign(seed=seed, fold=k))
        raw_preds[seed], shr_preds[seed] = (raw, fold_of), (shr, fold_of.copy())

    return NestedResult(
        raw=assemble_cv_result(f"{name}_raw", train, folds, raw_preds, targets),
        shrunk=assemble_cv_result(f"{name}_shrunk", train, folds, shr_preds, targets),
        alphas=pd.DataFrame(alpha_rows),
        curves=pd.DataFrame(curve_rows),
        inner_folds=pd.concat(inner_parts, ignore_index=True)[
            ["seed", "fold", ID_COL, GROUP_COL, "inner_fold"]],
        importance=pd.concat(imp_parts, ignore_index=True) if imp_parts else None,
    )

