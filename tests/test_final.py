"""Final E7 fit: fidelity to E7, missing labels, selection, alignment, averaging, validation."""

import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest

from obscura.cv import iter_splits, make_folds
from obscura.data import GROUP_COL, ID_COL, PROJECT_ROOT, TARGETS
from obscura.final import (
    CANDIDATE_GROUPS,
    SUBMISSION_COLUMNS,
    build_candidates,
    build_submission,
    fit_final_seed,
    run_final,
    validate_submission,
)
from obscura.models import xgb_factory
from obscura.selection import nested_feature_set_cv
from obscura.shrinkage import inner_seed

nan = np.nan
CANDS = {"F0": ["base"], "Fjunk": ["base", "junk1", "junk2"], "Fsig": ["base", "sig"]}


def small(features):
    return xgb_factory(features, n_estimators=30, min_child_weight=5)


def toy(n_sites=24, per_site=12, seed=0, labelled=True):
    rng = np.random.default_rng(seed)
    n = n_sites * per_site
    df = pd.DataFrame({ID_COL: [f"id{seed}_{i:05d}" for i in range(n)],
                       GROUP_COL: np.repeat([f"s{seed}_{i:02d}" for i in range(n_sites)], per_site),
                       "base": rng.normal(size=n), "sig": rng.normal(size=n),
                       "junk1": rng.normal(size=n), "junk2": rng.normal(size=n)})
    if labelled:
        df["t_no2"] = 1.5 * df["sig"] + 0.3 * rng.normal(size=n)
        df["t_aai"] = 1.5 * df["sig"] + 0.3 * rng.normal(size=n)
        df["t_ch4"] = rng.normal(size=n)
        df["t_co"] = 0.5 * df["base"] + rng.normal(size=n)
        df["t_firms"] = 0.5 * df["base"] + rng.normal(size=n)
        df.loc[rng.random(n) < 0.6, "t_ch4"] = nan      # target-specific missingness
        df.loc[rng.random(n) < 0.1, "t_no2"] = nan
    return df


def make_test_and_sample(n=40):
    te = toy(n_sites=4, per_site=n // 4, seed=9, labelled=False).drop(columns=[GROUP_COL])
    sample = pd.DataFrame({ID_COL: te[ID_COL].sample(frac=1, random_state=1).tolist(),
                           **{t: 0.0 for t in TARGETS}})
    return te, sample


# ----------------------------------------------------------------------------- fidelity to E7

def test_candidate_definitions_match_e7_runner():
    spec = importlib.util.spec_from_file_location(
        "e7runner", PROJECT_ROOT / "scripts" / "run_e7_target_selection.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # main() is guarded; import has no side effects
    assert mod.CANDIDATE_GROUPS == CANDIDATE_GROUPS
    meta = PROJECT_ROOT / "reports" / "cv" / "E7_selected_shrunk_cv1_meta.json"
    if meta.exists():
        from obscura.chip_features import CACHE_PATH, feature_groups
        from obscura.data import load_tables
        if CACHE_PATH.exists():
            base = load_tables()[3]
            chip_cols = [c for c in pd.read_parquet(CACHE_PATH).columns if c != ID_COL]
            sizes = {c: len(f) for c, f in build_candidates(base, feature_groups(chip_cols)).items()}
            assert sizes == json.loads(meta.read_text())["candidates"]


def test_final_fit_reproduces_e7_outer_fold_step():
    """Final fit on an outer training partition (with E7's inner seed) must give exactly E7's
    selections and outer predictions for that fold: same methodology, different partition."""
    df = toy()
    folds = make_folds(df, 3, [0])
    e7 = nested_feature_set_cv(CANDS, small, df, folds, [0], n_inner=3)
    for k, tr, va in iter_splits(folds, 0, df[ID_COL]):
        fit = fit_final_seed(CANDS, df.iloc[tr], seed=0, inner_rs=inner_seed(0, k),
                             factory=small, n_inner=3)
        sel_e7 = e7.selections.query("fold == @k").set_index("target")
        sel_f = fit.selections.set_index("target")
        assert sel_f.loc[TARGETS, "selected"].tolist() == sel_e7.loc[TARGETS, "selected"].tolist()
        np.testing.assert_allclose(sel_f.loc[TARGETS, "alpha_selected"],
                                   sel_e7.loc[TARGETS, "alpha_selected"])
        _, shr = fit.predict(df.iloc[va])
        oof = e7.selected.oof.set_index(ID_COL).loc[df[ID_COL].iloc[va]]
        np.testing.assert_allclose(shr, oof[[f"pred_{t}" for t in TARGETS]].to_numpy())


def test_selection_rule_is_min_inner_rmse_with_ties_to_simpler():
    fit = fit_final_seed(CANDS, toy(), seed=0, inner_rs=0, factory=small, n_inner=3)
    names = list(CANDS)
    for _, r in fit.selections.iterrows():
        inner = np.array([r[f"inner_rmse_{c}"] for c in names])
        best = inner.min()
        assert r["selected"] == names[int(np.flatnonzero(inner <= best + 1e-12)[0])]
        assert r["inner_rmse_selected"] == pytest.approx(best)
    sel = fit.selections.set_index("target")["selected"]
    assert sel["t_no2"] == "Fsig" and sel["t_aai"] == "Fsig"


# ----------------------------------------------------------------------------- missing labels

def test_missing_labels_handled_per_target():
    df = toy()
    fit = fit_final_seed(CANDS, df, seed=0, inner_rs=0, factory=small, n_inner=3)
    s = fit.selections.set_index("target")
    for t in TARGETS:
        assert s.loc[t, "n_labelled"] == df[t].notna().sum()
        assert s.loc[t, "train_mean"] == pytest.approx(df[t].mean())      # labelled-only mean
        model = fit.fits[s.loc[t, "selected"]].model
        assert model.n_train_[t] == df[t].notna().sum()                 # refit on labelled rows
    te, _ = make_test_and_sample()
    _, shr = fit.predict(te)
    assert np.isfinite(shr).all() and shr.shape == (len(te), len(TARGETS))


def test_target_with_no_labels_raises():
    df = toy()
    df["t_ch4"] = nan
    with pytest.raises(ValueError):
        fit_final_seed(CANDS, df, seed=0, inner_rs=0, factory=small, n_inner=3)


def test_missing_feature_values_in_test_are_predicted():
    fit = fit_final_seed(CANDS, toy(), seed=0, inner_rs=0, factory=small, n_inner=3)
    te, _ = make_test_and_sample()
    te.loc[:5, ["sig", "junk1"]] = nan
    _, shr = fit.predict(te)
    assert np.isfinite(shr).all()


# ----------------------------------------------------------------------------- alignment

def test_predictions_follow_sample_id_not_row_order():
    fit = fit_final_seed(CANDS, toy(), seed=0, inner_rs=0, factory=small, n_inner=3)
    te, sample = make_test_and_sample()
    _, p1 = fit.predict(te)
    shuffled = te.sample(frac=1, random_state=5)
    _, p2 = fit.predict(shuffled)
    s1 = build_submission(te[ID_COL], p1, sample)
    s2 = build_submission(shuffled[ID_COL], p2, sample)
    pd.testing.assert_frame_equal(s1, s2)
    assert s1[ID_COL].tolist() == sample[ID_COL].tolist()


def test_build_submission_rejects_id_mismatch():
    _, sample = make_test_and_sample()
    ids = sample[ID_COL].tolist()
    p = np.zeros((len(ids), 5))
    with pytest.raises(ValueError, match="differ"):
        build_submission(ids[:-1] + ["unknown"], p, sample)
    with pytest.raises(ValueError, match="duplicate"):
        build_submission(ids[:-1] + ids[:1], p, sample)


# ----------------------------------------------------------------------------- validation

@pytest.fixture
def good():
    _, sample = make_test_and_sample()
    sub = sample.copy()
    sub[TARGETS] = np.random.default_rng(0).normal(size=(len(sub), 5))
    return sub, sample


def test_validate_accepts_good(good):
    validate_submission(*good)
    assert SUBMISSION_COLUMNS == list(good[1].columns)


@pytest.mark.parametrize("mutate, msg", [
    (lambda s: s.drop(columns="t_co"), "columns"),
    (lambda s: s[[ID_COL, "t_no2", "t_ch4", "t_co", "t_aai", "t_firms"]], "columns"),
    (lambda s: s.rename(columns={"t_aai": "aai"}), "columns"),
    (lambda s: s.iloc[:-1], "row count"),
    (lambda s: pd.concat([s, s.iloc[:1]]), "row count"),
    (lambda s: s.iloc[::-1].reset_index(drop=True), "order"),
    (lambda s: s.assign(t_ch4=lambda d: d.t_ch4.where(d.index != 3, np.nan)), "non-finite"),
    (lambda s: s.assign(t_firms=lambda d: d.t_firms.where(d.index != 0, np.inf)), "non-finite"),
    (lambda s: s.assign(t_co="x"), "non-numeric"),
])
def test_validate_rejects(good, mutate, msg):
    sub, sample = good
    with pytest.raises(ValueError, match=msg):
        validate_submission(mutate(sub.copy()), sample)


# ----------------------------------------------------------------------------- end to end

def test_run_final_end_to_end(tmp_path):
    train = toy()
    te, sample = make_test_and_sample()
    out, sub_path = tmp_path / "final", tmp_path / "sub.csv"
    man = run_final(train, te, sample, CANDS, [0, 1], out, sub_path, factory=small, n_inner=3,
                    log=lambda m: None)
    sub = pd.read_csv(sub_path)
    validate_submission(sub, sample)
    # average of the two seeds' shrunk predictions, per target
    s0 = pd.read_csv(out / "seed0" / "test_predictions_shrunk.csv")
    s1 = pd.read_csv(out / "seed1" / "test_predictions_shrunk.csv")
    np.testing.assert_allclose(sub[TARGETS].to_numpy(), (s0[TARGETS].to_numpy()
                                                         + s1[TARGETS].to_numpy()) / 2)
    for s in (0, 1):
        sel = pd.read_csv(out / f"seed{s}" / "selections.csv")
        assert set(sel.target) == set(TARGETS)
        assert {"selected", "alpha_selected", "inner_rmse_selected"} <= set(sel.columns)
        idx = json.loads((out / f"seed{s}" / "models" / "models_index.json").read_text())
        assert len(idx) == 5 and all((out / f"seed{s}" / "models" / m["model_file"]).exists()
                                     for m in idx)
        assert man["seeds_detail"][s]["models_reload_identical"]
    assert man["n_test"] == len(te) and man["seeds"] == [0, 1]
    assert json.loads((out / "manifest.json").read_text())["submission_sha256"]


def test_run_final_is_reproducible(tmp_path):
    train = toy()
    te, sample = make_test_and_sample()
    for name in ("a", "b"):
        run_final(train, te, sample, CANDS, [0], tmp_path / name, tmp_path / f"{name}.csv",
                  factory=small, n_inner=3, log=lambda m: None)
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()


def test_run_final_rejects_test_with_targets_or_missing_features(tmp_path):
    train = toy()
    te, sample = make_test_and_sample()
    with pytest.raises(ValueError, match="target"):
        run_final(train, te.assign(t_co=0.0), sample, CANDS, [0], tmp_path / "x",
                  tmp_path / "x.csv", factory=small, n_inner=3, log=lambda m: None)
    with pytest.raises(ValueError, match="missing"):
        run_final(train, te.drop(columns="sig"), sample, CANDS, [0], tmp_path / "y",
                  tmp_path / "y.csv", factory=small, n_inner=3, log=lambda m: None)


# ----------------------------------------------------------------------------- safe finalisation

def _final_looking(tmp_path, out):
    """Everything that would look like a completed run."""
    return {
        "submission": (tmp_path / "sub.csv").exists(),
        "tmp_leftovers": [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")],
        "manifest": (out / "manifest.json").exists(),
        "averaged": (out / "final_predictions_averaged.csv").exists(),
    }


NOTHING_FINAL = {"submission": False, "tmp_leftovers": [], "manifest": False, "averaged": False}


@pytest.mark.parametrize("corrupt, msg", [
    (lambda text: "\n".join(text.splitlines()[:-1]) + "\n", "row count"),     # truncated write
    (lambda text: text.replace(text.splitlines()[1].split(",")[1],             # changed value
                               str(float(text.splitlines()[1].split(",")[1]) + 1e-6), 1),
     "round-trip"),
])
def test_failed_roundtrip_leaves_no_final_submission(tmp_path, monkeypatch, corrupt, msg):
    from obscura import final

    real = final.submission_csv_text
    monkeypatch.setattr(final, "submission_csv_text", lambda sub: corrupt(real(sub)))
    te, sample = make_test_and_sample()
    out = tmp_path / "final"
    with pytest.raises(ValueError, match=msg):
        run_final(toy(), te, sample, CANDS, [0], out, tmp_path / "sub.csv", factory=small,
                  n_inner=3, log=lambda m: None)
    assert _final_looking(tmp_path, out) == NOTHING_FINAL


def test_failed_protected_check_leaves_no_final_submission(tmp_path):
    te, sample = make_test_and_sample()
    out, sub_path = tmp_path / "final", tmp_path / "sub.csv"
    seen = {}

    def failing_check():
        # runs while the CSV is still temporary: final name absent, hidden temp present
        seen["final_exists"] = sub_path.exists()
        seen["tmp"] = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
        raise AssertionError("protected files changed: ['reports/cv/x.csv']")

    with pytest.raises(AssertionError, match="protected files changed"):
        run_final(toy(), te, sample, CANDS, [0], out, sub_path, factory=small, n_inner=3,
                  log=lambda m: None, protected_check=failing_check)
    assert seen["final_exists"] is False and len(seen["tmp"]) == 1
    assert seen["tmp"][0].startswith(".sub.csv.")
    assert _final_looking(tmp_path, out) == NOTHING_FINAL


def test_success_order_rename_then_manifest_last(tmp_path):
    te, sample = make_test_and_sample()
    out, sub_path = tmp_path / "final", tmp_path / "sub.csv"
    calls = []
    man = run_final(toy(), te, sample, CANDS, [0], out, sub_path, factory=small, n_inner=3,
                    log=lambda m: None, protected_check=lambda: calls.append(sub_path.exists()))
    assert calls == [False]                        # check ran once, before the rename
    assert man["status"] == "success" and "protected files unchanged" in man["validation"]
    on_disk = json.loads((out / "manifest.json").read_text())
    assert on_disk["status"] == "success"
    from obscura.final import sha256_file
    assert on_disk["submission_sha256"] == sha256_file(sub_path)
    assert (out / "manifest.json").stat().st_mtime_ns >= sub_path.stat().st_mtime_ns
    assert (out / "manifest.json").stat().st_mtime_ns >= \
        (out / "final_predictions_averaged.csv").stat().st_mtime_ns
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


# ----------------------------------------------------------------------------- --force cleanup

def _layout(tmp_path):
    root, subs = tmp_path / "outputs/models/final_e7", tmp_path / "outputs/submissions"
    run = root / "seeds0-1-2"
    (run / "seed0").mkdir(parents=True)
    (run / "seed0" / "x.csv").write_text("x")
    (root / "seeds5").mkdir()                       # another run: must survive
    subs.mkdir(parents=True)
    (subs / "e7_final_seeds0-1-2.csv").write_text("s")
    (subs / "other.csv").write_text("o")            # unrelated file: must survive
    return root, subs, run


def test_clean_previous_deletes_exactly_own_outputs(tmp_path):
    from obscura.final import clean_previous_outputs
    root, subs, run = _layout(tmp_path)
    clean_previous_outputs(run, subs / "e7_final_seeds0-1-2.csv", root, subs)
    assert not run.exists() and not (subs / "e7_final_seeds0-1-2.csv").exists()
    assert (root / "seeds5").exists() and (subs / "other.csv").exists()


@pytest.mark.parametrize("which", ["dir_outside", "dir_name", "sub_outside", "sub_name"])
def test_clean_previous_refuses_foreign_paths(tmp_path, which):
    from obscura.final import clean_previous_outputs
    root, subs, run = _layout(tmp_path)
    args = {"dir_outside": (tmp_path / "seeds0-1-2", subs / "e7_final_seeds0-1-2.csv"),
            "dir_name": (root / "important", subs / "e7_final_seeds0-1-2.csv"),
            "sub_outside": (run, tmp_path / "e7_final_seeds0-1-2.csv"),
            "sub_name": (run, subs / "other.csv")}[which]
    with pytest.raises(ValueError, match="refusing"):
        clean_previous_outputs(*args, root, subs)
    assert run.exists() and (subs / "other.csv").exists()


def test_clean_previous_refuses_symlink(tmp_path):
    from obscura.final import clean_previous_outputs
    root, subs, _ = _layout(tmp_path)
    target = tmp_path / "precious"
    target.mkdir()
    (target / "keep.txt").write_text("k")
    link = root / "seeds9"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError):
        clean_previous_outputs(link, subs / "e7_final_seeds9.csv", root, subs)
    assert (target / "keep.txt").exists()


def test_clean_previous_raises_on_deletion_failure(tmp_path):
    from obscura.final import clean_previous_outputs
    root, subs, run = _layout(tmp_path)
    locked = run / "seed0"
    os.chmod(locked, 0o500)                         # cannot delete x.csv inside
    try:
        with pytest.raises(PermissionError):
            clean_previous_outputs(run, subs / "e7_final_seeds0-1-2.csv", root, subs)
    finally:
        os.chmod(locked, 0o700)
    assert (locked / "x.csv").exists()               # failure surfaced, not silently ignored
