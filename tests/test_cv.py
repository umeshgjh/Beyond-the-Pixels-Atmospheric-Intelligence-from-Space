"""Site-grouped folds: no leakage, full coverage, reproducibility, shared across models."""

import numpy as np
import pandas as pd
import pytest

from obscura.baselines import ConstantModel, TrainMeanModel
from obscura.cv import (
    CVConfig,
    cross_validate,
    fold_col,
    folds_fingerprint,
    iter_splits,
    load_or_create_folds,
    make_folds,
    validate_folds,
)
from obscura.data import DATA_DIR, GROUP_COL, ID_COL, TARGETS, load_tables

# ----------------------------------------------------------------------------- synthetic data

def synthetic(n_sites=20, rows_per_site=(3, 15), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sites):
        for _ in range(rng.integers(*rows_per_site)):
            rows.append({ID_COL: f"id{len(rows):05d}", GROUP_COL: f"site{s:02d}",
                         "x": rng.normal(), **{t: rng.normal() for t in TARGETS}})
    df = pd.DataFrame(rows)
    for t in TARGETS:
        df.loc[rng.random(len(df)) < 0.3, t] = np.nan
    return df


def assert_no_site_leak(folds, ids, seeds):
    sites = folds.set_index(ID_COL)[GROUP_COL]
    for seed in seeds:
        for _, tr, va in iter_splits(folds, seed, ids):
            tr_sites = set(sites.loc[ids.iloc[tr]])
            va_sites = set(sites.loc[ids.iloc[va]])
            assert tr_sites.isdisjoint(va_sites), f"seed {seed}: sites in both train and val"


def test_synthetic_folds_no_leak_and_full_coverage():
    df = synthetic()
    folds = make_folds(df, n_splits=5, seeds=[0, 1, 2])
    assert_no_site_leak(folds, df[ID_COL], [0, 1, 2])
    for seed in [0, 1, 2]:
        idx_seen = np.concatenate([va for _, _, va in iter_splits(folds, seed, df[ID_COL])])
        assert sorted(idx_seen) == list(range(len(df)))  # each row validated exactly once


def test_folds_independent_of_row_order_and_deterministic():
    df = synthetic()
    a = make_folds(df, 5, [0, 1])
    b = make_folds(df.sample(frac=1, random_state=123), 5, [0, 1])
    pd.testing.assert_frame_equal(a, b)
    assert folds_fingerprint(a) == folds_fingerprint(b)


def test_different_seeds_give_different_folds():
    folds = make_folds(synthetic(), 5, [0, 1])
    assert not (folds[fold_col(0)] == folds[fold_col(1)]).all()


def test_validate_folds_catches_split_site():
    df = synthetic()
    folds = make_folds(df, 5, [0])
    cfg = CVConfig(1, GROUP_COL, 5, (0,), folds_path=None)
    validate_folds(folds, df, cfg)
    bad = folds.copy()
    i = bad.index[bad[GROUP_COL] == "site00"][0]
    bad.loc[i, fold_col(0)] = (bad.loc[i, fold_col(0)] + 1) % 5
    with pytest.raises(ValueError, match="split across folds"):
        validate_folds(bad, df, cfg)


def test_cross_validate_oof_and_train_mean_uses_only_training_fold():
    df = synthetic()
    folds = make_folds(df, 5, [0, 1])
    res = cross_validate(TrainMeanModel, df, ["x"], folds, [0, 1])
    assert len(res.oof) == 2 * len(df) and len(res.fold_metrics) == 10
    oof = res.oof[res.oof.seed == 0].set_index(ID_COL).loc[df[ID_COL]]
    for k in range(5):
        va = (oof["fold"] == k).to_numpy()
        expected = df.loc[~va, TARGETS].mean().to_numpy()  # NaN-skipping, training rows only
        np.testing.assert_allclose(oof.loc[va, [f"pred_{t}" for t in TARGETS]].iloc[0], expected)


def test_cross_validate_handles_missing_targets_in_scoring():
    df = synthetic()
    folds = make_folds(df, 5, [0])
    res = cross_validate(lambda: ConstantModel(0.0), df, ["x"], folds, [0])
    rep = res.repeat_metrics.iloc[0]
    for t in TARGETS:
        y = df[t].dropna()
        assert rep[f"n_{t}"] == len(y)
        assert rep[f"rmse_{t}"] == pytest.approx(np.sqrt(np.mean(y**2)))


# ----------------------------------------------------------------------------- real data

needs_data = pytest.mark.skipif(not (DATA_DIR / "train.csv").exists(), reason="data not present")


@pytest.fixture(scope="module")
def real():
    train, _, _, _ = load_tables()
    cfg = CVConfig.load()
    return train, cfg, load_or_create_folds(train, cfg)


@needs_data
def test_saved_folds_no_site_in_train_and_val(real):
    train, cfg, folds = real
    validate_folds(folds, train, cfg)
    assert_no_site_leak(folds, train[ID_COL], cfg.seeds)


@needs_data
def test_saved_folds_reproducible_from_config(real):
    train, cfg, folds = real
    regenerated = make_folds(train, cfg.n_splits, cfg.seeds, cfg.group_col)
    pd.testing.assert_frame_equal(folds.reset_index(drop=True), regenerated, check_dtype=False)


@needs_data
def test_every_fold_has_labels_for_every_target(real):
    train, cfg, folds = real
    merged = train.merge(folds[[ID_COL, *map(fold_col, cfg.seeds)]], on=ID_COL)
    for seed in cfg.seeds:
        counts = merged.groupby(fold_col(seed))[TARGETS].count()
        assert (counts > 0).all().all(), f"seed {seed}: a fold lacks labels\n{counts}"
