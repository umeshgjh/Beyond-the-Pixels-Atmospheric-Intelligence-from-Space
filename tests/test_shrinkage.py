"""E4 nested shrinkage: site separation, missing labels, training-mean isolation, maths."""

import numpy as np
import pandas as pd
import pytest

from obscura.cv import make_folds
from obscura.data import GROUP_COL, ID_COL, TARGETS
from obscura.models import PerTargetModel, xgb_factory
from obscura.shrinkage import (
    ALPHA_GRID,
    alpha_curve,
    fit_nested_shrinkage,
    labelled_mean,
    nested_shrinkage_cv,
    select_alpha,
    shrink,
)

nan = np.nan
FEATS = ["a", "b"]


def toy(n_sites=24, per_site=12, seed=0):
    rng = np.random.default_rng(seed)
    n = n_sites * per_site
    site = np.repeat([f"s{i:02d}" for i in range(n_sites)], per_site)
    df = pd.DataFrame({ID_COL: [f"id{i:05d}" for i in range(n)], GROUP_COL: site,
                       "a": rng.normal(size=n), "b": rng.normal(size=n)})
    site_effect = pd.Series(rng.normal(size=n_sites), index=np.unique(site))[site].to_numpy()
    df["t_ch4"] = rng.normal(size=n)                       # pure noise -> alpha should be small
    df["t_no2"] = df["a"] + 0.3 * rng.normal(size=n)       # strong signal -> alpha large
    df["t_co"] = 0.3 * df["b"] + rng.normal(size=n)
    df["t_aai"] = df["a"] - df["b"] + 0.2 * rng.normal(size=n)
    df["t_firms"] = site_effect + 0.5 * rng.normal(size=n)
    df.loc[rng.random(n) < 0.6, "t_ch4"] = nan             # heavy, target-specific missingness
    df.loc[rng.random(n) < 0.1, "t_no2"] = nan
    return df


class MeanModel:
    """Predicts the labelled training mean per target, offset by feature a (deterministic)."""

    def fit(self, X, Y):
        self.m = labelled_mean(Y)
        return self

    def predict(self, X):
        return self.m + X[["a"]].to_numpy()


def small_xgb(seed):
    return xgb_factory(FEATS, n_estimators=30, min_child_weight=5)(seed)


# ----------------------------------------------------------------------------- maths

def test_alpha_grid():
    assert len(ALPHA_GRID) == 21 and ALPHA_GRID[0] == 0.0 and ALPHA_GRID[-1] == 1.0
    np.testing.assert_allclose(np.diff(ALPHA_GRID), 0.05)


def test_shrink_formula():
    pred = np.array([[2.0, 10.0], [4.0, -10.0]])
    mean = np.array([1.0, 0.0])
    np.testing.assert_allclose(shrink(pred, mean, [0.0, 0.0]), [[1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(shrink(pred, mean, [1.0, 1.0]), pred)
    np.testing.assert_allclose(shrink(pred, mean, [0.5, 0.25]), [[1.5, 2.5], [2.5, -2.5]])


def test_select_alpha_recovers_known_optimum():
    rng = np.random.default_rng(0)
    n = 500
    mean = np.zeros((n, 2))
    pred = rng.normal(size=(n, 2))
    y = np.column_stack([0.3 * pred[:, 0], 0.85 * pred[:, 1]])  # exact optimum 0.30 / 0.85
    alpha = select_alpha(alpha_curve(y, pred, mean))
    np.testing.assert_allclose(alpha, [0.30, 0.85])


def test_alpha_curve_uses_row_specific_means():
    y = np.array([[1.0], [11.0]])
    pred = np.array([[3.0], [13.0]])
    mean = np.array([[1.0], [11.0]])  # each row's own inner-train mean
    curve = alpha_curve(y, pred, mean)
    assert curve[0, 0] == pytest.approx(0.0) and select_alpha(curve)[0] == 0.0


def test_missing_labels_affect_only_their_target():
    rng = np.random.default_rng(1)
    pred = rng.normal(size=(300, 2))
    y = np.column_stack([0.5 * pred[:, 0], 0.5 * pred[:, 1]])
    mean = np.zeros_like(y)
    base = alpha_curve(y, pred, mean)
    y2 = y.copy()
    y2[:200, 0] = nan
    pred2 = pred.copy()
    pred2[:200, 0] = 1e6  # garbage where target 0 is unlabelled must be ignored
    curve = alpha_curve(y2, pred2, mean)
    np.testing.assert_allclose(curve[:, 1], base[:, 1])
    assert select_alpha(curve)[0] == 0.5


def test_ties_choose_smaller_alpha():
    curve = np.array([[1.0], [0.5], [0.5], [0.7]])
    assert select_alpha(curve, np.array([0.0, 0.1, 0.2, 0.3]))[0] == 0.1


def test_labelled_mean_skips_nan_and_rejects_empty():
    Y = pd.DataFrame({"x": [1.0, nan, 5.0], "y": [2.0, 2.0, 2.0]})
    np.testing.assert_allclose(labelled_mean(Y), [3.0, 2.0])
    with pytest.raises(ValueError):
        labelled_mean(pd.DataFrame({"x": [nan, nan]}))


# ----------------------------------------------------------------------------- nested fit

def test_inner_folds_are_site_grouped_and_inside_partition():
    df = toy()
    outer = make_folds(df, 4, [0])
    part = df[outer.set_index(ID_COL).loc[df[ID_COL], "fold_s0"].to_numpy() != 0]
    fit = fit_nested_shrinkage(part, FEATS, MeanModel, inner_random_state=7, n_inner=4)
    inner = fit.inner_folds
    assert set(inner[ID_COL]) == set(part[ID_COL])  # only outer-training rows
    assert (inner.groupby(GROUP_COL)["inner_fold"].nunique() == 1).all()  # no site crosses
    assert sorted(inner["inner_fold"].unique()) == [0, 1, 2, 3]


def test_training_mean_uses_only_partition_labelled_rows():
    df = toy()
    fit = fit_nested_shrinkage(df.iloc[:200], FEATS, MeanModel, 3, n_inner=4)
    np.testing.assert_allclose(fit.mean, df.iloc[:200][TARGETS].mean().to_numpy())


def test_nested_cv_site_separation_everywhere():
    df = toy()
    folds = make_folds(df, 4, [0, 1])
    res = nested_shrinkage_cv(small_xgb, df, FEATS, folds, [0, 1], n_inner=3)
    outer = folds.set_index(ID_COL)
    for (seed, k), g in res.inner_folds.groupby(["seed", "fold"]):
        # inner rows never include outer-validation rows of this outer fold
        assert (outer.loc[g[ID_COL], f"fold_s{seed}"] != k).all()
        assert (g.groupby(GROUP_COL)["inner_fold"].nunique() == 1).all()
        val_sites = set(outer.index[outer[f"fold_s{seed}"] == k].map(outer[GROUP_COL]))
        assert val_sites.isdisjoint(g[GROUP_COL])


def test_outer_validation_labels_cannot_influence_alpha_or_predictions():
    """Corrupt the labels of outer fold 0 (seed 0). Alphas, means and predictions for that
    fold must be bit-identical, since its own labels are never seen when fitting it."""
    df = toy()
    folds = make_folds(df, 4, [0])
    a = nested_shrinkage_cv(small_xgb, df, FEATS, folds, [0], n_inner=3)
    in_f0 = folds.set_index(ID_COL).loc[df[ID_COL], "fold_s0"].to_numpy() == 0
    bad = df.copy()
    bad.loc[in_f0, TARGETS] = 1e3
    bad.loc[in_f0 & (np.arange(len(df)) % 2 == 0), "t_no2"] = nan  # also change missingness
    b = nested_shrinkage_cv(small_xgb, bad, FEATS, folds, [0], n_inner=3)
    pd.testing.assert_frame_equal(a.alphas.query("fold == 0"), b.alphas.query("fold == 0"))
    oa, ob = a.shrunk.oof.query("fold == 0"), b.shrunk.oof.query("fold == 0")
    pd.testing.assert_frame_equal(oa, ob)
    # sanity: other folds DO see the corrupted rows in training, so they change
    assert not a.alphas.query("fold != 0").equals(b.alphas.query("fold != 0"))


def test_alpha_reflects_signal_strength_and_raw_matches_plain_model():
    df = toy(n_sites=30)
    folds = make_folds(df, 3, [0])
    res = nested_shrinkage_cv(small_xgb, df, FEATS, folds, [0], n_inner=3)
    med = res.alphas.groupby("target")["alpha"].median()
    assert med["t_no2"] >= 0.8 and med["t_aai"] >= 0.8 and med["t_ch4"] <= 0.5
    # raw outer predictions == a plain per-target model fit on the same partition
    tr = folds.set_index(ID_COL).loc[df[ID_COL], "fold_s0"].to_numpy() != 0
    plain = small_xgb(0).fit(df.loc[tr, FEATS], df.loc[tr, TARGETS]).predict(df.loc[~tr, FEATS])
    raw = res.raw.oof.set_index(ID_COL).loc[df.loc[~tr, ID_COL]].filter(like="pred_").to_numpy()
    np.testing.assert_array_equal(raw, plain)
    # shrunk = mean + alpha * (raw - mean) using the logged alpha and mean
    al = res.alphas.query("fold == 0").set_index("target").loc[TARGETS]
    shr = res.shrunk.oof.set_index(ID_COL).loc[df.loc[~tr, ID_COL]].filter(like="pred_")
    np.testing.assert_allclose(shr.to_numpy(),
                               shrink(raw, al["train_mean"].to_numpy(), al["alpha"].to_numpy()))


def test_forbidden_features_rejected():
    df = toy()
    with pytest.raises(ValueError, match="forbidden"):
        fit_nested_shrinkage(df, ["a", GROUP_COL], lambda: PerTargetModel(MeanModel, ["a"]), 0)
