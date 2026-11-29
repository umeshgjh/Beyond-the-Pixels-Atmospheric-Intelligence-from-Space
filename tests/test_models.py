"""Per-target GBM wrapper: independent missing-label handling, no site_key, reproducibility."""

import numpy as np
import pandas as pd
import pytest

from obscura.cv import cross_validate, make_folds
from obscura.data import GROUP_COL, ID_COL, TARGETS
from obscura.models import PerTargetModel, lgbm_factory, xgb_factory


class RecordingEstimator:
    """Records the training rows it sees; predicts their mean."""

    seen: list

    def fit(self, X, y):
        assert not np.isnan(y).any()
        RecordingEstimator.seen.append((list(X.index), len(y)))
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def toy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({ID_COL: [f"id{i:04d}" for i in range(n)],
                       GROUP_COL: [f"s{i % 12:02d}" for i in range(n)],
                       "a": rng.normal(size=n), "b": rng.normal(size=n)})
    for j, t in enumerate(TARGETS):
        df[t] = df["a"] * (j + 1) + rng.normal(scale=0.1, size=n)
    df.loc[: n // 2, "t_ch4"] = np.nan   # heavy missingness in one target only
    df.loc[::7, "t_no2"] = np.nan
    return df


def test_each_target_trained_on_its_own_labelled_rows():
    df = toy()
    RecordingEstimator.seen = []
    PerTargetModel(RecordingEstimator, ["a", "b"]).fit(df[["a", "b"]], df[TARGETS])
    for (idx, n), t in zip(RecordingEstimator.seen, TARGETS):
        expected = list(df.index[df[t].notna()])
        assert idx == expected and n == len(expected), t


@pytest.mark.parametrize("bad", [GROUP_COL, ID_COL, "t_co"])
def test_forbidden_features_rejected(bad):
    with pytest.raises(ValueError, match="forbidden"):
        PerTargetModel(RecordingEstimator, ["a", bad])
    df = toy()
    with pytest.raises(ValueError, match="forbidden"):
        cross_validate(lambda: None, df, ["a", bad], make_folds(df, 3, [0]), [0])


def test_model_only_sees_listed_features():
    df = toy()
    m = PerTargetModel(RecordingEstimator, ["a"])
    m.fit(df[["a", "b", GROUP_COL]], df[TARGETS])  # extra columns are ignored
    assert m.features == ["a"]


@pytest.mark.parametrize("factory", [lgbm_factory, xgb_factory])
def test_gbm_learns_signal_and_is_deterministic(factory):
    df = toy(n=600)
    make = factory(["a", "b"], n_estimators=50, min_child_samples=5) if factory is lgbm_factory \
        else factory(["a", "b"], n_estimators=50, min_child_weight=5)
    p1 = make(0).fit(df[["a", "b"]], df[TARGETS]).predict(df[["a", "b"]])
    p2 = make(0).fit(df[["a", "b"]], df[TARGETS]).predict(df[["a", "b"]])
    np.testing.assert_array_equal(p1, p2)
    assert p1.shape == (len(df), len(TARGETS)) and np.isfinite(p1).all()
    for j, t in enumerate(TARGETS):
        m = df[t].notna()
        assert np.corrcoef(p1[m, j], df.loc[m, t])[0, 1] > 0.9


def test_seeded_cross_validate_records_importance():
    df = toy(n=300)
    folds = make_folds(df, 3, [0, 1])
    res = cross_validate(lgbm_factory(["a", "b"], n_estimators=20, min_child_samples=5),
                         df, ["a", "b"], folds, [0, 1], seeded_factory=True)
    assert res.importance is not None and len(res.importance) == 2 * 3 * 2
    assert not res.oof.filter(like="pred_").isna().any().any()
