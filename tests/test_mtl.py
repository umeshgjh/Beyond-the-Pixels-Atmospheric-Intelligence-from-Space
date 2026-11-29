"""E9 multi-task MLP: masking, balancing, fold-local preprocessing, leakage, resume, aggregation.

Needs torch (skipped otherwise). On macOS run separately from the GBM tests (see conftest.py):
    uv run --with torch==2.11.0 pytest tests/test_mtl.py
"""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from obscura.cv import make_folds
from obscura.data import GROUP_COL, ID_COL, TARGETS
from obscura.mtl import (
    FoldPreprocessor,
    MTLConfig,
    MultiTaskMLP,
    aggregate,
    run_dir,
    run_fold,
)
from obscura.vision.checkpoint import load_checkpoint
from obscura.vision.model import masked_mse
from obscura.vision.train import make_split

nan = np.nan
FEATS = ["a", "b", "c"]


def toy(n_sites=15, per_site=12, seed=0):
    rng = np.random.default_rng(seed)
    n = n_sites * per_site
    df = pd.DataFrame({ID_COL: [f"id{i:05d}" for i in range(n)],
                       GROUP_COL: np.repeat([f"s{i:02d}" for i in range(n_sites)], per_site),
                       "a": rng.normal(size=n), "b": rng.exponential(size=n),
                       "c": rng.normal(size=n)})
    df.loc[rng.random(n) < 0.2, "c"] = nan                       # structural feature missingness
    for j, t in enumerate(TARGETS):
        df[t] = (j + 1) * df["a"] + 0.3 * rng.normal(size=n)
    df.loc[rng.random(n) < 0.65, "t_ch4"] = nan                  # t_ch4-like missingness
    df.loc[rng.random(n) < 0.05, "t_no2"] = nan
    return df


@pytest.fixture
def setup(tmp_path):
    df = toy()
    folds = make_folds(df, 3, [0, 1])
    cfg = MTLConfig(run_root=str(tmp_path / "runs"), hidden=[16, 8], head_hidden=8,
                    batch_size=32, max_epochs=6, patience=50, n_quantiles=50, n_inner=3)
    return df, folds, cfg


# ----------------------------------------------------------------------------- loss / masking

def test_masked_loss_ignores_values_at_missing_labels():
    torch.manual_seed(0)
    pred = torch.randn(10, 5, requires_grad=True)
    y = torch.randn(10, 5)
    y[torch.rand(10, 5) < 0.4] = nan
    l1 = masked_mse(pred, y)
    y2 = y.clone()
    y2[torch.isnan(y)] = nan                   # same mask
    pred2 = pred.detach().clone()
    pred2[torch.isnan(y)] = 1e6                # garbage where labels are missing
    l2 = masked_mse(pred2, y2)
    assert float(l1.detach()) == pytest.approx(float(l2))
    l1.backward()
    assert torch.all(pred.grad[torch.isnan(y)] == 0)


def test_loss_balances_targets_regardless_of_label_count():
    """Each target contributes its own mean squared error with equal weight: a target with
    1 label weighs as much as one with 100."""
    pred = torch.zeros(100, 2)
    y = torch.full((100, 2), nan)
    y[:, 0] = 1.0              # 100 labels, error 1 each -> MSE 1
    y[0, 1] = 3.0              # 1 label,  error 3     -> MSE 9
    assert float(masked_mse(pred, y)) == pytest.approx((1 + 9) / 2)


def test_missing_labels_never_treated_as_zero(setup):
    """End to end: training with NaN labels differs from (wrong) zero-filling of missing labels.
    Garbage-invariance at missing positions is checked directly on the loss above."""
    df, folds, cfg = setup
    a = run_fold(cfg, df, FEATS, folds, 0, 0, log=lambda m: None)
    zero = df.copy()
    zero[TARGETS] = zero[TARGETS].fillna(0.0)
    cfg_z = MTLConfig(**{**cfg.__dict__, "run_root": cfg.run_root + "_z"})
    run_fold(cfg_z, zero, FEATS, folds, 0, 0, log=lambda m: None)
    pa = pd.read_parquet(run_dir(cfg, 0, 0) / "preds_val.parquet")
    pb = pd.read_parquet(run_dir(cfg_z, 0, 0) / "preds_val.parquet")
    assert not np.allclose(pa["pred_t_ch4"], pb["pred_t_ch4"])
    assert a["outer_train_label_counts"]["t_ch4"] < a["n_outer_train"]


# ----------------------------------------------------------------------------- preprocessing

def test_preprocessor_fits_on_given_rows_only_and_handles_missing():
    df = toy()
    tr, other = df.iloc[:100], df.iloc[100:].copy()
    other["a"] += 100.0                                           # very different distribution
    pre = FoldPreprocessor(FEATS, n_quantiles=50).fit(tr)
    assert pre.fitted_on_ == sorted(tr[ID_COL])
    assert pre.median_[0] == pytest.approx(np.nanmedian(tr["a"]))
    Z = pre.transform(other)
    assert np.isfinite(Z).all() and Z.shape[1] == pre.n_out == 3 + 1   # 'c' gets an indicator
    np.testing.assert_array_equal(Z[:, -1], other["c"].isna().to_numpy().astype(np.float32))
    assert Z[:, 0].min() > 3                                       # extrapolates to the tail


def test_forbidden_features_rejected():
    with pytest.raises(ValueError, match="forbidden"):
        FoldPreprocessor(["a", GROUP_COL])


def test_model_shapes():
    m = MultiTaskMLP(7, 5, (16, 8), 4, 0.0)
    assert m(torch.randn(3, 7)).shape == (3, 5) and len(m.heads) == 5


# ----------------------------------------------------------------------------- leakage

def test_two_stage_fitting_rows(setup):
    """Stage 1 preprocessing on inner-train; final preprocessing, scaler and model on the full
    outer-training partition (inner-train + holdout); outer validation never used for fitting."""
    import pickle

    df, folds, cfg = setup
    summ = run_fold(cfg, df, FEATS, folds, 1, 2, log=lambda m: None)
    s = make_split(df, folds, 1, 2, n_inner=3)
    rd = run_dir(cfg, 1, 2)
    pre1 = pickle.loads((rd / "preprocessor_stage1.pkl").read_bytes())
    pre2 = pickle.loads((rd / "preprocessor_full.pkl").read_bytes())
    outer_train_ids = sorted(set(s.inner_train[ID_COL]) | set(s.holdout[ID_COL]))
    assert pre1.fitted_on_ == sorted(s.inner_train[ID_COL])
    assert pre2.fitted_on_ == outer_train_ids
    assert not set(pre2.fitted_on_) & set(s.val[ID_COL])
    outer_train = pd.concat([s.inner_train, s.holdout])
    np.testing.assert_allclose(summ["target_scaler"]["mean"],
                               outer_train[TARGETS].mean().to_numpy(), rtol=1e-5)
    assert summ["final_model_fitted_on"].startswith("outer-train")
    assert summ["final_preprocessor_rows"] == len(outer_train) == summ["n_outer_train"]
    pv = pd.read_parquet(rd / "preds_val.parquet")
    assert set(pv[ID_COL]) == set(s.val[ID_COL])


def test_refit_runs_exactly_best_epoch_plus_one(setup):
    df, folds, cfg = setup
    summ = run_fold(cfg, df, FEATS, folds, 0, 0, log=lambda m: None)
    rd = run_dir(cfg, 0, 0)
    stage1 = json.loads((rd / "stage1.json").read_text())
    refit_log = pd.read_csv(rd / "log_refit.csv")
    assert summ["refit_epochs"] == stage1["best_epoch"] + 1 == len(refit_log)
    assert refit_log.epoch.tolist() == list(range(stage1["best_epoch"] + 1))
    hold = pd.read_parquet(rd / "preds_holdout_stage1.parquet")   # honest stage-1 holdout preds
    assert set(hold[ID_COL]) == set(make_split(df, folds, 0, 0, n_inner=3).holdout[ID_COL])


def test_refit_changes_predictions_vs_inner_train_only(setup):
    df, folds, cfg = setup
    no_refit = MTLConfig(**{**cfg.__dict__, "run_root": cfg.run_root + "_nr", "refit_full": False})
    a = run_fold(cfg, df, FEATS, folds, 0, 1, log=lambda m: None)
    b = run_fold(no_refit, df, FEATS, folds, 0, 1, log=lambda m: None)
    assert b["final_model_fitted_on"].startswith("inner-train") and b["refit_epochs"] == 0
    assert a["best_epoch"] == b["best_epoch"]                       # same stage 1
    pa = pd.read_parquet(run_dir(cfg, 0, 1) / "preds_val.parquet")
    pb = pd.read_parquet(run_dir(no_refit, 0, 1) / "preds_val.parquet")
    assert not np.allclose(pa.filter(like="pred_"), pb.filter(like="pred_"))
    assert cfg.hash() != no_refit.hash()


def test_outer_validation_labels_cannot_affect_training(setup):
    df, folds, cfg = setup
    a = run_fold(cfg, df, FEATS, folds, 0, 1, log=lambda m: None)
    bad = df.copy()
    in_val = folds.set_index(ID_COL).loc[bad[ID_COL], "fold_s0"].to_numpy() == 1
    bad.loc[in_val, TARGETS] = 77.0
    bad.loc[in_val & (np.arange(len(bad)) % 2 == 0), "t_co"] = nan
    cfg_b = MTLConfig(**{**cfg.__dict__, "run_root": cfg.run_root + "_b"})
    b = run_fold(cfg_b, bad, FEATS, folds, 0, 1, log=lambda m: None)
    pd.testing.assert_frame_equal(pd.read_parquet(run_dir(cfg, 0, 1) / "preds_val.parquet"),
                                  pd.read_parquet(run_dir(cfg_b, 0, 1) / "preds_val.parquet"))
    assert a["best_epoch"] == b["best_epoch"]


# ----------------------------------------------------------------------------- resume / aggregate

@pytest.mark.parametrize("cuts", [(2,), (2, 5), (7,)])
def test_resume_reproduces_uninterrupted_run(setup, cuts):
    """Interrupt in stage 1, across the stage boundary, and inside stage 2; resuming must give
    bit-identical weights and predictions to an uninterrupted run."""
    df, folds, cfg = setup
    straight = MTLConfig(**{**cfg.__dict__, "run_root": cfg.run_root + "_s"})
    run_fold(straight, df, FEATS, folds, 0, 2, log=lambda m: None)
    best = json.loads((run_dir(straight, 0, 2) / "stage1.json").read_text())["best_epoch"]
    total = 6 + best + 1
    for c in cuts:
        if c < total:
            r = run_fold(cfg, df, FEATS, folds, 0, 2, log=lambda m: None, stop_after_epochs=c)
            assert r.get("interrupted") or (run_dir(cfg, 0, 2) / "done.json").exists()
        if (run_dir(cfg, 0, 2) / "done.json").exists():
            break
    run_fold(cfg, df, FEATS, folds, 0, 2, log=lambda m: None)
    for name in ("stage1_last.pt", "refit_last.pt"):
        a = load_checkpoint(run_dir(straight, 0, 2) / name)["model"]
        b = load_checkpoint(run_dir(cfg, 0, 2) / name)["model"]
        for k in a:
            torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    pd.testing.assert_frame_equal(pd.read_parquet(run_dir(straight, 0, 2) / "preds_val.parquet"),
                                  pd.read_parquet(run_dir(cfg, 0, 2) / "preds_val.parquet"))
    assert pd.read_csv(run_dir(cfg, 0, 2) / "log_stage1.csv").epoch.tolist() == list(range(6))
    assert pd.read_csv(run_dir(cfg, 0, 2) / "log_refit.csv").epoch.tolist() == list(range(best + 1))


def test_resume_refuses_changed_config_and_skips_done(setup):
    df, folds, cfg = setup
    run_fold(cfg, df, FEATS, folds, 1, 0, log=lambda m: None, stop_after_epochs=1)
    with pytest.raises(RuntimeError, match="config"):
        run_fold(MTLConfig(**{**cfg.__dict__, "lr": 0.5}), df, FEATS, folds, 1, 0,
                 log=lambda m: None)
    run_fold(cfg, df, FEATS, folds, 1, 0, log=lambda m: None)
    logs = []
    run_fold(cfg, df, FEATS, folds, 1, 0, log=logs.append)
    assert logs == ["[seed1 fold0] already complete"]


def test_aggregate_alignment_and_masked_counts(setup):
    df, folds, cfg = setup
    with pytest.raises(RuntimeError, match="incomplete"):
        aggregate(cfg, df, folds, [0], 3)
    for k in range(3):
        run_fold(cfg, df, FEATS, folds, 0, k, log=lambda m: None)
    res, runs = aggregate(cfg, df, folds, [0], 3)
    assert len(res.oof) == len(df) and len(runs) == 3
    for k in range(3):
        pv = pd.read_parquet(run_dir(cfg, 0, k) / "preds_val.parquet").set_index(ID_COL)
        np.testing.assert_allclose(res.oof.set_index(ID_COL).loc[pv.index].filter(like="pred_"),
                                   pv.filter(like="pred_"))
    rep = res.repeat_metrics.iloc[0]
    for t in TARGETS:
        assert rep[f"n_{t}"] == df[t].notna().sum()
    assert json.loads((run_dir(cfg, 0, 0) / "done.json").read_text())["n_parameters"] > 0
