"""E7 nested per-target feature-set selection: leakage, correctness, reproducibility."""

import numpy as np
import pandas as pd
import pytest

from obscura.cv import make_folds
from obscura.data import GROUP_COL, ID_COL, TARGETS
from obscura.models import xgb_factory
from obscura.selection import choose, nested_feature_set_cv
from obscura.shrinkage import nested_shrinkage_cv

nan = np.nan


def toy(n_sites=24, per_site=12, seed=0):
    """t_no2 depends on 'sig'; t_ch4 is noise; other targets weakly on 'base'."""
    rng = np.random.default_rng(seed)
    n = n_sites * per_site
    df = pd.DataFrame({ID_COL: [f"id{i:05d}" for i in range(n)],
                       GROUP_COL: np.repeat([f"s{i:02d}" for i in range(n_sites)], per_site),
                       "base": rng.normal(size=n), "sig": rng.normal(size=n),
                       "junk1": rng.normal(size=n), "junk2": rng.normal(size=n)})
    df["t_no2"] = 1.5 * df["sig"] + 0.3 * rng.normal(size=n)
    df["t_aai"] = 1.5 * df["sig"] + 0.3 * rng.normal(size=n)
    df["t_ch4"] = rng.normal(size=n)
    df["t_co"] = 0.5 * df["base"] + rng.normal(size=n)
    df["t_firms"] = 0.5 * df["base"] + rng.normal(size=n)
    df.loc[rng.random(n) < 0.5, "t_ch4"] = nan   # target-specific missingness
    df.loc[rng.random(n) < 0.1, "t_no2"] = nan
    return df


CANDS = {"F0": ["base"], "Fjunk": ["base", "junk1", "junk2"], "Fsig": ["base", "sig"]}


def small(features):
    return xgb_factory(features, n_estimators=30, min_child_weight=5)


def run(df, folds, seeds=(0,)):
    return nested_feature_set_cv(CANDS, small, df, folds, list(seeds), n_inner=3)


def test_choose_ties_go_to_first():
    assert choose(np.array([0.5, 0.4, 0.4])) == 1
    assert choose(np.array([0.4, 0.4])) == 0


def test_selects_informative_set_per_target():
    df = toy()
    r = run(df, make_folds(df, 3, [0]))
    picks = r.selections.groupby("target").selected.agg(lambda s: s.value_counts().idxmax())
    assert picks["t_no2"] == "Fsig" and picks["t_aai"] == "Fsig"


def test_selected_prediction_matches_chosen_candidate():
    """For each row/target the selected shrunk prediction equals that candidate's prediction."""
    df = toy()
    r = run(df, make_folds(df, 3, [0]))
    sel = r.selected.oof.set_index([ID_COL, "seed", "fold"])
    for c, res in r.candidates.items():  # noqa: PERF102 (c used in query string)
        cand = res.oof.set_index([ID_COL, "seed", "fold"]).loc[sel.index]
        for t in TARGETS:
            folds_c = r.selections.query("target == @t and selected == @c")["fold"]
            m = sel.index.get_level_values("fold").isin(folds_c)
            np.testing.assert_allclose(sel.loc[m, f"pred_{t}"], cand.loc[m, f"pred_{t}"])


def test_candidates_equal_plain_nested_shrinkage():
    """Each candidate column = what nested_shrinkage_cv gives for that set alone (E4/E6 path)."""
    df = toy()
    folds = make_folds(df, 3, [0])
    r = run(df, folds)
    for c, feats in CANDS.items():
        alone = nested_shrinkage_cv(small(feats), df, feats, folds, [0], n_inner=3)
        pd.testing.assert_frame_equal(r.candidates[c].oof.drop(columns=[]),
                                      alone.shrunk.oof, check_names=False)


def test_inner_folds_site_grouped_and_exclude_outer_validation():
    df = toy()
    folds = make_folds(df, 3, [0, 1])
    r = run(df, folds, seeds=(0, 1))
    outer = folds.set_index(ID_COL)
    for (s, k), g in r.inner_folds.groupby(["seed", "fold"]):
        assert (outer.loc[g[ID_COL], f"fold_s{s}"] != k).all()
        assert (g.groupby(GROUP_COL).inner_fold.nunique() == 1).all()


def test_outer_labels_cannot_influence_selection_or_predictions():
    df = toy()
    folds = make_folds(df, 3, [0])
    a = run(df, folds)
    in0 = folds.set_index(ID_COL).loc[df[ID_COL], "fold_s0"].to_numpy() == 0
    bad = df.copy()
    bad.loc[in0, TARGETS] = 100.0
    bad.loc[in0 & (np.arange(len(df)) % 2 == 0), "t_co"] = nan
    b = run(bad, folds)
    pd.testing.assert_frame_equal(a.selections.query("fold == 0").reset_index(drop=True),
                                  b.selections.query("fold == 0").reset_index(drop=True))
    pd.testing.assert_frame_equal(a.selected.oof.query("fold == 0"),
                                  b.selected.oof.query("fold == 0"))
    assert not a.selections.query("fold != 0").equals(b.selections.query("fold != 0"))


def test_missing_labels_scored_per_target_and_all_rows_predicted():
    df = toy()
    r = run(df, make_folds(df, 3, [0]))
    rep = r.selected.repeat_metrics.iloc[0]
    for t in TARGETS:
        assert rep[f"n_{t}"] == df[t].notna().sum()
    assert not r.selected.oof.filter(like="pred_").isna().any().any()


def test_reproducible():
    df = toy()
    folds = make_folds(df, 3, [0])
    a, b = run(df, folds), run(df, folds)
    pd.testing.assert_frame_equal(a.selected.oof, b.selected.oof)
    pd.testing.assert_frame_equal(a.selections, b.selections)


def test_forbidden_features_rejected():
    df = toy()
    with pytest.raises(ValueError, match="forbidden"):
        nested_feature_set_cv({"bad": ["base", GROUP_COL]}, small, df,
                              make_folds(df, 3, [0]), [0], n_inner=3)
