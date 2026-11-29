"""Final E9 fit + 80/20 blend: fidelity to E9, blend arithmetic, alignment, validation, resume,
leakage, and protection of the existing E7 submission. Needs torch (macOS: run separately)."""

import hashlib

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from obscura.cv import make_folds
from obscura.data import GROUP_COL, ID_COL, TARGETS
from obscura.final import finalize_submission, validate_submission
from obscura.final_mtl import (
    BLEND_W_E7,
    BLEND_W_E9,
    blend,
    clean_own_outputs,
    fit_two_stage,
    reload_predict,
)
from obscura.mtl import MTLConfig, run_dir, run_fold
from obscura.shrinkage import inner_seed
from obscura.vision.checkpoint import load_checkpoint
from obscura.vision.train import make_split

nan = np.nan
FEATS = ["a", "b", "c"]


def toy(n_sites=15, per_site=12, seed=0, prefix="id"):
    rng = np.random.default_rng(seed)
    n = n_sites * per_site
    df = pd.DataFrame({ID_COL: [f"{prefix}{i:05d}" for i in range(n)],
                       GROUP_COL: np.repeat([f"{prefix}s{i:02d}" for i in range(n_sites)], per_site),
                       "a": rng.normal(size=n), "b": rng.exponential(size=n),
                       "c": rng.normal(size=n)})
    df.loc[rng.random(n) < 0.2, "c"] = nan
    for j, t in enumerate(TARGETS):
        df[t] = (j + 1) * df["a"] + 0.3 * rng.normal(size=n)
    df.loc[rng.random(n) < 0.65, "t_ch4"] = nan
    return df


def test_frame(n=40):
    te = toy(n_sites=4, per_site=n // 4, seed=7, prefix="te").drop(columns=[GROUP_COL, *TARGETS])
    sample = pd.DataFrame({ID_COL: te[ID_COL].sample(frac=1, random_state=3).tolist(),
                           **{t: 0.0 for t in TARGETS}})
    return te, sample


test_frame.__test__ = False  # helper, not a test


@pytest.fixture
def cfg(tmp_path):
    return MTLConfig(run_root=str(tmp_path / "cv"), hidden=[16, 8], head_hidden=8, batch_size=32,
                     max_epochs=6, patience=50, n_quantiles=50, n_inner=3)


# ----------------------------------------------------------------------------- fidelity

def test_two_stage_reproduces_e9_outer_fold_predictions(cfg, tmp_path):
    """With E9's per-fold seeds and the outer-training rows as the partition, the final fit gives
    exactly E9's outer-fold predictions: same methodology, different partition."""
    df = toy()
    folds = make_folds(df, 3, [0])
    for k in range(3):
        run_fold(cfg, df, FEATS, folds, 0, k, log=lambda m: None)
        s = make_split(df, folds, 0, k, n_inner=3)
        part = df[~df[ID_COL].isin(set(s.val[ID_COL]))]
        out = fit_two_stage(cfg, FEATS, part, inner_seed(0, k), 10_000 * 0 + k,
                            tmp_path / f"final{k}", {"val": s.val}, log=lambda m: None)
        e9 = pd.read_parquet(run_dir(cfg, 0, k) / "preds_val.parquet")
        np.testing.assert_array_equal(out["preds"]["val"],
                                      e9[[f"pred_{t}" for t in TARGETS]].to_numpy())


def test_partition_is_all_rows_and_refit_epochs(cfg, tmp_path):
    df = toy()
    te, _ = test_frame()
    out = fit_two_stage(cfg, FEATS, df, 0, 9, tmp_path / "r", {"test": te}, log=lambda m: None)
    assert out["n_partition"] == len(df) and out["refit_epochs"] == out["best_epoch"] + 1
    assert len(pd.read_csv(tmp_path / "r" / "log_refit.csv")) == out["refit_epochs"]
    import pickle
    pre = pickle.loads((tmp_path / "r" / "preprocessor_full.pkl").read_bytes())
    assert pre.fitted_on_ == sorted(df[ID_COL])                    # all labelled train rows
    assert not set(pre.fitted_on_) & set(te[ID_COL])                # never the test set


def test_test_frame_cannot_influence_training(cfg, tmp_path):
    df = toy()
    te, _ = test_frame()
    a = fit_two_stage(cfg, FEATS, df, 0, 9, tmp_path / "a", {"test": te}, log=lambda m: None)
    te2 = te.copy()
    te2[FEATS] = te2[FEATS] * 50 + 1000                             # wildly different test data
    b = fit_two_stage(cfg, FEATS, df, 0, 9, tmp_path / "b", {"test": te2}, log=lambda m: None)
    assert a["best_epoch"] == b["best_epoch"] and a["target_scaler"] == b["target_scaler"]
    wa = load_checkpoint(tmp_path / "a" / "final_model.pt")["model"]
    wb = load_checkpoint(tmp_path / "b" / "final_model.pt")["model"]
    for k in wa:
        torch.testing.assert_close(wa[k], wb[k], rtol=0, atol=0)
    with pytest.raises(ValueError, match="overlaps"):
        fit_two_stage(cfg, FEATS, df, 0, 9, tmp_path / "c", {"bad": df.iloc[:5]},
                      log=lambda m: None)


def test_missing_labels_and_test_missing_features(cfg, tmp_path):
    df = toy()
    te, _ = test_frame()
    te.loc[:5, "c"] = nan
    out = fit_two_stage(cfg, FEATS, df, 0, 9, tmp_path / "m", {"test": te}, log=lambda m: None)
    assert np.isfinite(out["preds"]["test"]).all()
    np.testing.assert_allclose(out["target_scaler"]["mean"], df[TARGETS].mean().to_numpy(),
                               rtol=1e-5)                            # labelled-only means


@pytest.mark.parametrize("cut", [2, 8])          # interrupt inside stage 1 / inside the refit
def test_resume_reproduces_uninterrupted(cfg, tmp_path, cut):
    df = toy()
    te, _ = test_frame()
    straight = fit_two_stage(cfg, FEATS, df, 0, 9, tmp_path / "s", {"test": te},
                             log=lambda m: None)
    assert cut < 6 + straight["refit_epochs"]
    r = fit_two_stage(cfg, FEATS, df, 0, 9, tmp_path / "i", {"test": te}, log=lambda m: None,
                      stop_after_epochs=cut)
    assert r["interrupted"] and r["stage"] == (1 if cut <= 6 else 2)
    logs = []
    resumed = fit_two_stage(cfg, FEATS, df, 0, 9, tmp_path / "i", {"test": te}, log=logs.append)
    assert any("resumed" in m for m in logs)
    np.testing.assert_array_equal(straight["preds"]["test"], resumed["preds"]["test"])


def test_reload_reproduces_predictions(cfg, tmp_path):
    df = toy()
    te, _ = test_frame()
    out = fit_two_stage(cfg, FEATS, df, 0, 9, tmp_path / "r", {"test": te}, log=lambda m: None)
    np.testing.assert_array_equal(reload_predict(tmp_path / "r", cfg, te), out["preds"]["test"])


# ----------------------------------------------------------------------------- blend

def _preds(sample, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({ID_COL: sample[ID_COL].sample(frac=1, random_state=seed).tolist(),
                         **{t: rng.normal(size=len(sample)) for t in TARGETS}})


def test_blend_weights_fixed_and_exact():
    assert BLEND_W_E9 == 0.20 and BLEND_W_E7 == pytest.approx(0.80)
    _, sample = test_frame()
    e7, e9 = _preds(sample, 1), _preds(sample, 2)                  # different row orders
    out = blend(e7, e9, sample)
    validate_submission(out, sample)
    a = e7.set_index(ID_COL).loc[sample[ID_COL], TARGETS].to_numpy()
    b = e9.set_index(ID_COL).loc[sample[ID_COL], TARGETS].to_numpy()
    np.testing.assert_allclose(out[TARGETS].to_numpy(), 0.8 * a + 0.2 * b, rtol=0, atol=1e-15)
    assert out[ID_COL].tolist() == sample[ID_COL].tolist()
    # row-level spot check by id
    sid = sample[ID_COL].iloc[7]
    exp = 0.8 * e7.set_index(ID_COL).loc[sid, "t_co"] + 0.2 * e9.set_index(ID_COL).loc[sid, "t_co"]
    assert out.set_index(ID_COL).loc[sid, "t_co"] == pytest.approx(exp, abs=1e-15)


@pytest.mark.parametrize("break_it, msg", [
    (lambda d: d.iloc[:-1], "ids differ"),
    (lambda d: pd.concat([d.iloc[:-1], d.iloc[:1]]), "duplicate"),
    (lambda d: d.assign(t_aai=lambda x: x.t_aai.where(x.index != 2, nan)), "non-finite"),
    (lambda d: d[[ID_COL, "t_no2", "t_ch4", "t_co", "t_aai", "t_firms"]], "columns"),
])
def test_blend_rejects_bad_inputs(break_it, msg):
    _, sample = test_frame()
    e7, e9 = _preds(sample, 1), _preds(sample, 2)
    with pytest.raises(ValueError, match=msg):
        blend(e7, break_it(e9.copy()), sample)
    with pytest.raises(ValueError, match=msg):
        blend(break_it(e7.copy()), e9, sample)


# ----------------------------------------------------------------------------- E7 protection

def test_e7_submission_protected_on_success_and_failure(tmp_path):
    subs = tmp_path / "outputs/submissions"
    subs.mkdir(parents=True)
    _, sample = test_frame()
    e7_path = subs / "e7_final_seeds0-1-2.csv"
    e7 = _preds(sample, 1).set_index(ID_COL).loc[sample[ID_COL]].reset_index()
    e7.to_csv(e7_path, index=False)
    e7_sha = hashlib.sha256(e7_path.read_bytes()).hexdigest()
    out = blend(e7, _preds(sample, 2), sample)
    new = subs / "e7e9_blend80_20_seeds0-1-2.csv"

    def e7_check():
        if hashlib.sha256(e7_path.read_bytes()).hexdigest() != e7_sha:
            raise AssertionError("E7 submission changed")

    finalize_submission(out, sample, new, checks=[e7_check])
    assert new.exists() and hashlib.sha256(e7_path.read_bytes()).hexdigest() == e7_sha
    # a failing check leaves no new blend file and never touches E7
    new.unlink()
    with pytest.raises(AssertionError):
        finalize_submission(out, sample, new, checks=[lambda: (_ for _ in ()).throw(
            AssertionError("protected files changed"))])
    assert not new.exists() and not [p for p in subs.iterdir() if p.name.endswith(".tmp")]
    assert hashlib.sha256(e7_path.read_bytes()).hexdigest() == e7_sha


def test_force_cleanup_cannot_touch_e7_or_foreign_paths(tmp_path):
    root, subs = tmp_path / "outputs/models/final_e9", tmp_path / "outputs/submissions"
    run = root / "seeds0-1-2"
    run.mkdir(parents=True)
    subs.mkdir(parents=True)
    e7 = subs / "e7_final_seeds0-1-2.csv"
    e7.write_text("e7")
    own = subs / "e7e9_blend80_20_seeds0-1-2.csv"
    own.write_text("b")
    for bad in (e7, subs / "other.csv", tmp_path / "e7e9_blend80_20_x.csv"):
        with pytest.raises(ValueError, match="refusing"):
            clean_own_outputs(run, bad, root, subs, protected=[e7])
    with pytest.raises(ValueError, match="refusing"):
        clean_own_outputs(tmp_path / "seeds0-1-2", own, root, subs, protected=[e7])
    clean_own_outputs(run, own, root, subs, protected=[e7])
    assert not run.exists() and not own.exists() and e7.read_text() == "e7"
