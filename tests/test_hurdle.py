"""E5 hurdle model: floor detection, prediction construction, missing labels, leakage."""

import numpy as np
import pandas as pd
import pytest

from obscura.cv import make_folds
from obscura.data import DATA_DIR, GROUP_COL, ID_COL, load_tables
from obscura.hurdle import (
    HurdleModel,
    PlattCalibrator,
    above_floor,
    combine,
    detect_floor,
    fit_nested_hurdle,
    nested_hurdle_cv,
    xgb_hurdle_factory,
)
from obscura.models import XGB_PARAMS
from obscura.shrinkage import shrink

nan = np.nan
FEATS = ["a", "b"]
FLOOR = -0.439
REG = XGB_PARAMS | {"n_estimators": 30, "min_child_weight": 5}
CLF = XGB_PARAMS | {"n_estimators": 30, "min_child_weight": 1}


def toy(n_sites=24, per_site=15, seed=0, missing=0.0):
    rng = np.random.default_rng(seed)
    n = n_sites * per_site
    df = pd.DataFrame({ID_COL: [f"id{i:05d}" for i in range(n)],
                       GROUP_COL: np.repeat([f"s{i:02d}" for i in range(n_sites)], per_site),
                       "a": rng.normal(size=n), "b": rng.normal(size=n)})
    active = rng.random(n) < 1 / (1 + np.exp(-(2 * df["a"] - 1.5)))
    df["t_firms"] = np.where(active, 2.0 + 0.5 * df["b"] + 0.2 * rng.normal(size=n), FLOOR)
    df.loc[rng.random(n) < missing, "t_firms"] = nan
    return df


class ConstClf:
    def __init__(self, p):
        self.p = p

    def fit(self, X, z):
        self.seen = len(z)
        return self

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


class MeanReg:
    def fit(self, X, y):
        self.m, self.seen_y = float(np.mean(y)), np.asarray(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


# ----------------------------------------------------------------------------- floor

def test_detect_floor_exact_and_ignores_nan():
    y = np.array([FLOOR, FLOOR, nan, 1.2, FLOOR, 2.5, nan])
    assert detect_floor(y) == (FLOOR, 3)
    np.testing.assert_array_equal(above_floor(y, FLOOR),
                                  [False, False, False, True, False, True, False])


def test_detect_floor_rejects_continuous_target():
    with pytest.raises(ValueError, match="no floor"):
        detect_floor(np.random.default_rng(0).normal(size=100))


def test_floor_value_just_above_is_active():
    y = np.array([FLOOR] * 8 + [-0.413, 3.0])
    f, _ = detect_floor(y)
    assert above_floor(y, f).tolist() == [False] * 8 + [True, True]


@pytest.mark.skipif(not (DATA_DIR / "train.csv").exists(), reason="data not present")
def test_real_t_firms_floor():
    train, *_ = load_tables()
    f, n = detect_floor(train["t_firms"])
    assert f == pytest.approx(FLOOR) and n == 2657


# ----------------------------------------------------------------------------- construction

def test_combine_is_mixture_expectation():
    np.testing.assert_allclose(combine([0.0, 1.0, 0.25], [3.0, 3.0, 3.0], -1.0), [-1.0, 3.0, 0.0])


def test_hurdle_stages_see_correct_rows_and_skip_missing():
    df = toy(missing=0.2)
    clf, reg = ConstClf(0.3), MeanReg()
    m = HurdleModel(lambda: clf, lambda: reg, FEATS).fit(df[FEATS], df["t_firms"])
    y = df["t_firms"].to_numpy()
    assert clf.seen == np.sum(~np.isnan(y))                    # stage 1: all labelled rows
    np.testing.assert_array_equal(reg.seen_y, y[~np.isnan(y) & (y > FLOOR + 1e-6)])  # stage 2
    assert m.floor_ == FLOOR
    np.testing.assert_allclose(m.predict(df[FEATS].iloc[:3]),
                               0.3 * reg.m + 0.7 * FLOOR)


def test_degenerate_partitions():
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [0.0, 0.0, 0.0]})
    m = HurdleModel(lambda: ConstClf(0.5), MeanReg, FEATS).fit(X, [FLOOR] * 3)
    np.testing.assert_allclose(m.predict(X), FLOOR)


def test_platt_calibration_fixes_miscalibrated_probs():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.05, 0.6, 4000)
    z = rng.random(4000) < true_p
    biased = np.clip(true_p * 1.5, 0, 0.999)  # overconfident
    cal = PlattCalibrator().fit(biased, z).transform(biased)
    assert abs(cal.mean() - z.mean()) < 0.01
    assert abs(biased.mean() - z.mean()) > 0.05


# ----------------------------------------------------------------------------- nested / leakage

def small_factory():
    return xgb_hurdle_factory(FEATS, REG, CLF)


def test_nested_inner_folds_site_grouped_within_partition():
    df = toy()
    outer = make_folds(df, 4, [0])
    in_tr = outer.set_index(ID_COL).loc[df[ID_COL], "fold_s0"].to_numpy() != 0
    fit = fit_nested_hurdle(df[in_tr], FEATS, "t_firms", lambda: small_factory()(0), 5, n_inner=3)
    assert set(fit.inner_folds[ID_COL]) == set(df.loc[in_tr, ID_COL])
    assert (fit.inner_folds.groupby(GROUP_COL)["inner_fold"].nunique() == 1).all()
    assert fit.mean == pytest.approx(df.loc[in_tr, "t_firms"].mean())
    assert fit.calibration in ("none", "platt") and 0 <= fit.alpha <= 1


def test_outer_validation_labels_cannot_influence_fold():
    df = toy(missing=0.1)
    folds = make_folds(df, 4, [0])
    a = nested_hurdle_cv(small_factory(), df, FEATS, folds, [0], n_inner=3)
    in_f0 = folds.set_index(ID_COL).loc[df[ID_COL], "fold_s0"].to_numpy() == 0
    bad = df.copy()
    bad.loc[in_f0, "t_firms"] = 50.0                    # values
    bad.loc[in_f0 & (np.arange(len(df)) % 3 == 0), "t_firms"] = nan   # and missingness
    b = nested_hurdle_cv(small_factory(), bad, FEATS, folds, [0], n_inner=3)
    pd.testing.assert_frame_equal(a.selections.query("fold == 0"), b.selections.query("fold == 0"))
    cols = ["p_raw", "p_cal", "mu", "floor", "train_mean", "pred_hurdle_raw", "pred_hurdle_final"]
    pd.testing.assert_frame_equal(a.oof.query("fold == 0")[cols], b.oof.query("fold == 0")[cols])
    assert not a.selections.query("fold != 0").equals(b.selections.query("fold != 0"))


def test_final_prediction_construction_matches_logged_parts():
    df = toy()
    folds = make_folds(df, 3, [0])
    r = nested_hurdle_cv(small_factory(), df, FEATS, folds, [0], n_inner=3)
    o = r.oof.merge(r.selections[["seed", "fold", "alpha"]], on=["seed", "fold"])
    np.testing.assert_allclose(o.pred_hurdle_raw, combine(o.p_raw, o.mu, o.floor))
    np.testing.assert_allclose(o.pred_hurdle_final,
                               shrink(combine(o.p_cal, o.mu, o.floor), o.train_mean, o.alpha))
    assert ((o.p_raw >= 0) & (o.p_raw <= 1)).all()
    # with a learnable signal the hurdle should beat predicting the mean
    assert r.final.repeat_metrics["rmse_t_firms"].iloc[0] < df["t_firms"].std(ddof=0)


def test_missing_labels_not_scored_and_not_trained():
    df = toy(missing=0.3)
    folds = make_folds(df, 3, [0])
    r = nested_hurdle_cv(small_factory(), df, FEATS, folds, [0], n_inner=3)
    assert r.final.repeat_metrics["n_t_firms"].iloc[0] == df["t_firms"].notna().sum()
    assert np.isfinite(r.oof.pred_hurdle_final).all()  # still predicted for every row
    assert (r.selections.n_train_labelled < (folds.fold_s0 != 0).sum()).all()
