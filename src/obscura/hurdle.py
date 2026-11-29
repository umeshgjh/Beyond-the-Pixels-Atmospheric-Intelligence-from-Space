"""E5: two-stage hurdle model for a floor-inflated target (t_firms).

    stage 1  p(x)  = P(y > floor | x)                 classifier on all labelled rows
    stage 2  mu(x) = E[y | y > floor, x]              regressor on above-floor rows only
    pred     = p * mu + (1 - p) * floor               = E[y | x], the RMSE-optimal combination

The floor is detected from the *training partition's* labelled values (never hard-coded), so it
is fold-local like every other fitted quantity.

Nested selection (inner site-grouped CV inside each outer training partition only):
  * probability calibration: none vs Platt scaling fitted on inner OOF probabilities
  * shrinkage alpha toward the training mean (same rule and grid as E4)
chosen jointly by masked RMSE of the final continuous prediction on inner OOF rows.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from obscura.cv import assemble_cv_result, fold_col, iter_splits, make_folds
from obscura.data import GROUP_COL, ID_COL
from obscura.models import check_features
from obscura.shrinkage import ALPHA_GRID, N_INNER, alpha_curve, inner_seed, select_alpha, shrink

FLOOR_TOL = 1e-6
MIN_FLOOR_FRAC = 0.2       # refuse to call something a floor unless it holds >= 20% of labels
P_CLIP = 1e-4
CALIBRATIONS = ("none", "platt")


# ----------------------------------------------------------------------------- floor


def detect_floor(y, min_frac: float = MIN_FLOOR_FRAC, tol: float = FLOOR_TOL) -> tuple[float, int]:
    """Return (floor, n_at_floor): the minimum labelled value, if a mass point sits there.

    NaN = missing label, ignored. Raises if fewer than `min_frac` of labelled rows are at the
    minimum (then the target is not floor-inflated and a hurdle model makes no sense).
    """
    y = np.asarray(y, float)
    y = y[~np.isnan(y)]
    if len(y) == 0:
        raise ValueError("no labelled rows")
    floor = float(y.min())
    n = int((np.abs(y - floor) <= tol).sum())
    if n / len(y) < min_frac:
        raise ValueError(f"only {n}/{len(y)} rows at the minimum {floor}; no floor mass point")
    return floor, n


def above_floor(y, floor: float, tol: float = FLOOR_TOL) -> np.ndarray:
    """Boolean 'active' indicator; NaN labels -> False (callers must mask them separately)."""
    y = np.asarray(y, float)
    return ~np.isnan(y) & (y > floor + tol)


def combine(p, mu, floor: float) -> np.ndarray:
    """Expected value of the hurdle mixture."""
    p, mu = np.asarray(p, float), np.asarray(mu, float)
    return p * mu + (1.0 - p) * floor


# ----------------------------------------------------------------------------- calibration


def _logit(p):
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """Logistic regression on logit(p). Fit on inner OOF probabilities only."""

    def fit(self, p, z) -> PlattCalibrator:
        z = np.asarray(z, int)
        if z.min() == z.max():  # degenerate: keep raw probabilities
            self.lr_ = None
            return self
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], z)
        return self

    def transform(self, p) -> np.ndarray:
        if self.lr_ is None:
            return np.asarray(p, float)
        return self.lr_.predict_proba(_logit(p)[:, None])[:, 1]

    @property
    def coef(self) -> tuple[float, float]:
        if self.lr_ is None:
            return (float("nan"), float("nan"))
        return float(self.lr_.coef_[0, 0]), float(self.lr_.intercept_[0])


# ----------------------------------------------------------------------------- model


class HurdleModel:
    """Single-target hurdle model. fit(X, y) with y possibly containing NaN (masked out)."""

    def __init__(self, make_classifier: Callable[[], object], make_regressor: Callable[[], object],
                 features: Sequence[str]):
        check_features(features)
        self.make_classifier, self.make_regressor = make_classifier, make_regressor
        self.features = list(features)

    def fit(self, X: pd.DataFrame, y) -> HurdleModel:
        y = np.asarray(y, float)
        lab = ~np.isnan(y)
        self.floor_, self.n_floor_ = detect_floor(y[lab])
        z = above_floor(y, self.floor_)
        Xf = X[self.features]
        self.n_labelled_, self.n_active_ = int(lab.sum()), int(z.sum())
        self.p_const_ = None
        if self.n_active_ in (0, self.n_labelled_):  # degenerate partition: constant stage 1
            self.p_const_ = float(self.n_active_ > 0)
        else:
            self.clf_ = self.make_classifier().fit(Xf[lab], z[lab].astype(int))
        self.mu_const_ = None
        if self.n_active_ == 0:
            self.mu_const_ = self.floor_
        else:
            self.reg_ = self.make_regressor().fit(Xf[z], y[z])
        return self

    def predict_parts(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Xf = X[self.features]
        p = (np.full(len(X), self.p_const_) if self.p_const_ is not None
             else self.clf_.predict_proba(Xf)[:, 1])
        mu = (np.full(len(X), self.mu_const_) if self.mu_const_ is not None
              else np.asarray(self.reg_.predict(Xf), float))
        return np.asarray(p, float), mu

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p, mu = self.predict_parts(X)
        return combine(p, mu, self.floor_)


def xgb_hurdle_factory(features: Sequence[str], reg_params: dict, clf_params: dict):
    """seed -> fresh unfitted HurdleModel with XGBoost stages."""
    import xgboost as xgb

    def make(seed: int) -> HurdleModel:
        return HurdleModel(
            lambda: xgb.XGBClassifier(**clf_params, random_state=seed),
            lambda: xgb.XGBRegressor(**reg_params, random_state=seed),
            features,
        )

    return make


# ----------------------------------------------------------------------------- nested


@dataclass
class NestedHurdleFit:
    model: HurdleModel
    calibration: str
    calibrator: PlattCalibrator | None
    alpha: float
    mean: float
    inner: pd.DataFrame       # per inner-OOF row: sample_id, inner_fold, y, p, mu, floor, mean
    curves: pd.DataFrame      # calibration, alpha, inner_rmse
    inner_folds: pd.DataFrame

    def predict_parts(self, X):
        p_raw, mu = self.model.predict_parts(X)
        p = self.calibrator.transform(p_raw) if self.calibrator is not None else p_raw
        return p_raw, p, mu

    def predict(self, X):
        _, p, mu = self.predict_parts(X)
        return shrink(combine(p, mu, self.model.floor_), self.mean, self.alpha)


def fit_nested_hurdle(
    part: pd.DataFrame,
    features: Sequence[str],
    target: str,
    make_model: Callable[[], HurdleModel],
    inner_random_state: int,
    n_inner: int = N_INNER,
    grid: np.ndarray = ALPHA_GRID,
) -> NestedHurdleFit:
    """Select calibration + alpha on inner site-grouped OOF of `part` (outer training rows only),
    then refit the hurdle model on all of `part`."""
    check_features(features)
    part = part.reset_index(drop=True)
    X, y = part[list(features)], part[target].to_numpy(float)
    inner = make_folds(part, n_inner, [inner_random_state])

    n = len(part)
    p_oof, mu_oof = np.full(n, np.nan), np.full(n, np.nan)
    floor_row, mean_row, fold_row = np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1)
    for k, tr, va in iter_splits(inner, inner_random_state, part[ID_COL]):
        m = make_model().fit(X.iloc[tr], y[tr])
        p_oof[va], mu_oof[va] = m.predict_parts(X.iloc[va])
        floor_row[va], fold_row[va] = m.floor_, k
        mean_row[va] = np.nanmean(y[tr])
    assert np.isfinite(p_oof).all() and np.isfinite(mu_oof).all()

    lab = ~np.isnan(y)
    # z for calibration uses each row's own inner-train floor
    z = (y > floor_row + FLOOR_TOL) & lab
    calibrators = {"none": None, "platt": PlattCalibrator().fit(p_oof[lab], z[lab])}
    curves, best = [], None
    for c in CALIBRATIONS:
        p = p_oof if calibrators[c] is None else calibrators[c].transform(p_oof)
        pred = combine(p, mu_oof, floor_row)
        curve = alpha_curve(y[:, None], pred[:, None], mean_row[:, None], grid)[:, 0]
        a = float(select_alpha(curve[:, None], grid)[0])
        r = float(curve[np.flatnonzero(grid == a)[0]])
        curves += [{"calibration": c, "alpha": float(g), "inner_rmse": float(v)}
                   for g, v in zip(grid, curve)]
        if best is None or r < best[2] - 1e-12:  # ties keep the earlier (simpler) option
            best = (c, a, r)
    calib, alpha, _ = best

    model = make_model().fit(X, y)
    inner_rows = pd.DataFrame({ID_COL: part[ID_COL], "inner_fold": fold_row, "y": y,
                               "p": p_oof, "mu": mu_oof, "floor": floor_row, "mean": mean_row})
    inner_folds = inner.rename(columns={fold_col(inner_random_state): "inner_fold"})
    return NestedHurdleFit(model, calib, calibrators[calib], alpha, float(np.nanmean(y)),
                           inner_rows, pd.DataFrame(curves), inner_folds)


@dataclass
class NestedHurdleResult:
    raw: object          # CVResult: pure hurdle (uncalibrated p, alpha = 1)
    final: object        # CVResult: inner-selected calibration + shrinkage
    oof: pd.DataFrame    # sample_id, seed, fold, y, p_raw, p_cal, mu, floor, mean, pred_*
    selections: pd.DataFrame
    curves: pd.DataFrame
    inner_folds: pd.DataFrame


def nested_hurdle_cv(
    model_factory: Callable[[int], HurdleModel],
    train: pd.DataFrame,
    features: Sequence[str],
    folds: pd.DataFrame,
    seeds: Sequence[int],
    target: str = "t_firms",
    name: str = "E5_hurdle",
    n_inner: int = N_INNER,
    grid: np.ndarray = ALPHA_GRID,
) -> NestedHurdleResult:
    check_features(features)
    train = train.reset_index(drop=True)
    cols = [ID_COL, GROUP_COL, *features, target]
    raw_preds, fin_preds = {}, {}
    oof_parts, sel_rows, curve_parts, inner_parts = [], [], [], []

    for seed in seeds:
        n = len(train)
        raw, fin = np.full((n, 1), np.nan), np.full((n, 1), np.nan)
        p_raw, p_cal, mu = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        floor, mean, fold_of = np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1)
        for k, tr, va in iter_splits(folds, seed, train[ID_COL]):
            fit = fit_nested_hurdle(train.iloc[tr][cols], features, target,
                                    lambda s=seed: model_factory(s), inner_seed(seed, k),
                                    n_inner, grid)
            Xva = train.iloc[va][list(features)]
            pr, pc, m = fit.predict_parts(Xva)
            p_raw[va], p_cal[va], mu[va] = pr, pc, m
            raw[va, 0] = combine(pr, m, fit.model.floor_)
            fin[va, 0] = fit.predict(Xva)
            floor[va], mean[va], fold_of[va] = fit.model.floor_, fit.mean, k
            a, b = fit.calibrator.coef if fit.calibrator is not None else (np.nan, np.nan)
            sel_rows.append({
                "seed": seed, "fold": k, "calibration": fit.calibration, "alpha": fit.alpha,
                "platt_slope": a, "platt_intercept": b, "train_floor": fit.model.floor_,
                "n_train_floor": fit.model.n_floor_, "n_train_active": fit.model.n_active_,
                "n_train_labelled": fit.model.n_labelled_, "train_mean": fit.mean,
                **{f"inner_rmse_{r.calibration}_a{r.alpha:.2f}": r.inner_rmse
                   for r in fit.curves.itertuples() if r.alpha in (0.0, 1.0)},
                "inner_rmse_selected": float(fit.curves.query(
                    "calibration == @fit.calibration and alpha == @fit.alpha").inner_rmse.iloc[0]),
            })
            curve_parts.append(fit.curves.assign(seed=seed, fold=k))
            inner_parts.append(fit.inner_folds.assign(seed=seed, fold=k))
        raw_preds[seed], fin_preds[seed] = (raw, fold_of), (fin, fold_of.copy())
        oof_parts.append(pd.DataFrame({
            ID_COL: train[ID_COL], "seed": seed, "fold": fold_of, "y": train[target],
            "p_raw": p_raw, "p_cal": p_cal, "mu": mu, "floor": floor, "train_mean": mean,
            "pred_hurdle_raw": raw[:, 0], "pred_hurdle_final": fin[:, 0]}))

    return NestedHurdleResult(
        raw=assemble_cv_result(f"{name}_raw", train, folds, raw_preds, [target]),
        final=assemble_cv_result(f"{name}_final", train, folds, fin_preds, [target]),
        oof=pd.concat(oof_parts, ignore_index=True),
        selections=pd.DataFrame(sel_rows),
        curves=pd.concat(curve_parts, ignore_index=True),
        inner_folds=pd.concat(inner_parts, ignore_index=True)[
            ["seed", "fold", ID_COL, GROUP_COL, "inner_fold"]],
    )
