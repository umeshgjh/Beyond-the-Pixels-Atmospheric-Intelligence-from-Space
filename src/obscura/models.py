"""Tabular models: one independent regressor per target, each fit on that target's labelled rows.

Tree models need no fitted preprocessing (NaN handled natively, scale-invariant), so nothing is
learned outside `fit`; any future transform must also live inside `fit` to stay fold-local.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from obscura.data import GROUP_COL, ID_COL, TARGETS

# Site-constant features (EDA: 100% within-site constant -> pure site identifiers).
SITE_CONSTANT_FEATURES = ["elevation", "slope"]
FORBIDDEN_FEATURES = {GROUP_COL, ID_COL, *TARGETS}

N_JOBS = 8

# Conservative starting points, not tuned: shallow trees, large leaves, row/column subsampling.
# EDA showed weak row-level signal and strong site effects, so we bias toward underfitting.
LGBM_PARAMS = {
    "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4,
    "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
    "reg_lambda": 1.0, "n_jobs": N_JOBS, "verbose": -1, "deterministic": True,
    "force_row_wise": True,
}
XGB_PARAMS = {
    "n_estimators": 300, "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 50,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "tree_method": "hist",
    "n_jobs": N_JOBS,
}


def check_features(features: Sequence[str]) -> None:
    bad = FORBIDDEN_FEATURES.intersection(features)
    if bad:
        raise ValueError(f"forbidden columns used as features: {sorted(bad)}")


class PerTargetModel:
    """Fit `make_estimator()` separately for each target on rows where that target is labelled."""

    def __init__(self, make_estimator: Callable[[], object], features: Sequence[str]):
        check_features(features)
        self.make_estimator, self.features = make_estimator, list(features)

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame) -> PerTargetModel:
        self.targets_ = list(Y.columns)
        self.estimators_, self.n_train_ = {}, {}
        Xf = X[self.features]
        for t in self.targets_:
            m = Y[t].notna().to_numpy()
            if not m.any():
                raise ValueError(f"no labelled rows for {t}")
            self.estimators_[t] = self.make_estimator().fit(Xf[m], Y[t].to_numpy()[m])
            self.n_train_[t] = int(m.sum())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xf = X[self.features]
        return np.column_stack([self.estimators_[t].predict(Xf) for t in self.targets_])

    def feature_importance(self) -> pd.DataFrame:
        """Gain importance per target, normalised to sum to 1 within each target."""
        out = {}
        for t, est in self.estimators_.items():
            if hasattr(est, "booster_"):  # LightGBM
                imp = est.booster_.feature_importance(importance_type="gain")
            else:  # XGBoost
                score = est.get_booster().get_score(importance_type="total_gain")
                imp = np.array([score.get(f, 0.0) for f in self.features])
            out[t] = imp / imp.sum() if imp.sum() > 0 else imp
        return pd.DataFrame(out, index=self.features)


def lgbm_factory(features: Sequence[str], **overrides) -> Callable[[int], PerTargetModel]:
    """Return seed -> fresh PerTargetModel of LGBMRegressors."""
    import lightgbm as lgb

    def make(seed: int) -> PerTargetModel:
        params = LGBM_PARAMS | overrides | {"random_state": seed}
        return PerTargetModel(lambda: lgb.LGBMRegressor(**params), features)

    return make


def xgb_factory(features: Sequence[str], **overrides) -> Callable[[int], PerTargetModel]:
    import xgboost as xgb

    def make(seed: int) -> PerTargetModel:
        params = XGB_PARAMS | overrides | {"random_state": seed}
        return PerTargetModel(lambda: xgb.XGBRegressor(**params), features)

    return make
