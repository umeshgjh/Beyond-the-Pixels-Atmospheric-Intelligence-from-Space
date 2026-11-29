"""E8 image pipeline: channels, masking, alignment, fold isolation, checkpoint/resume.

Runs on CPU with tiny synthetic TIFFs. Skipped when torch is not installed (the project's base
environment); run with e.g. `uv run --with torch==2.11.0 pytest tests/test_vision.py`.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
tifffile = pytest.importorskip("tifffile")

from obscura.cv import make_folds
from obscura.data import GROUP_COL, ID_COL, TARGETS
from obscura.vision import checkpoint as ck
from obscura.vision.channels import (
    CHANNEL_NAMES,
    IN_CHANNELS,
    NormStats,
    augment,
    fit_norm_stats,
    preprocess,
)
from obscura.vision.dataset import ChipDataset, TargetScaler
from obscura.vision.model import ChipCNN, masked_mse
from obscura.vision.train import (
    FoldSplit,
    TrainConfig,
    aggregate,
    check_split,
    make_split,
    run_dir,
    run_fold,
)

nan = np.nan
UNIT = NormStats([0.0] * 12, [1.0] * 12, 0, 0, "unit")


def chip(level=2000, scl=5, cld=0, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((384, 384, 14), np.uint16)
    a[..., :12] = level + rng.integers(0, 100, size=(384, 384, 12))
    a[..., 12] = scl
    a[..., 13] = cld
    return a


# ----------------------------------------------------------------------------- channels

def test_preprocess_channels_shapes_and_semantics():
    a = chip(level=3000, scl=5, cld=40)
    a[0, 0, :12] = 0                                   # nodata pixel
    a[1, 1, 12] = 9                                    # cloud-high class
    a[2, 2, 10:12] = 30000                             # B11/B12 far above clip
    stats = NormStats([0.3] * 12, [0.1] * 12, 1, 1, "t")
    x = preprocess(a, stats)
    assert x.shape == (IN_CHANNELS, 384, 384) == (26, 384, 384) and x.dtype == np.float32
    assert len(CHANNEL_NAMES) == 26 and CHANNEL_NAMES[10:12] == ["refl_B11", "refl_B12"]
    expected = (np.clip(a[5, 5, 0] * 1e-4, 0, 2.0) - 0.3) / 0.1
    assert x[0, 5, 5] == pytest.approx(expected, rel=1e-5)
    assert (x[:12, 0, 0] == 0).all() and x[13, 0, 0] == 0 and x[13, 5, 5] == 1  # nodata/valid
    assert x[11, 2, 2] == pytest.approx((2.0 - 0.3) / 0.1)                       # clipped
    assert x[12, 5, 5] == pytest.approx(0.4)                                      # CLDPRB/100
    onehot = x[14:]
    assert np.allclose(onehot.sum(0), 1) and onehot[5, 5, 5] == 1 and onehot[9, 1, 1] == 1


def test_scl_out_of_range_and_bad_shape_rejected():
    a = chip(scl=12)
    with pytest.raises(ValueError, match="SCL"):
        preprocess(a, UNIT)
    with pytest.raises(ValueError, match="shape"):
        preprocess(np.zeros((10, 10, 14), np.uint16), UNIT)


def test_downsample_is_block_mean():
    a = chip(seed=1)
    full, half = preprocess(a, UNIT), preprocess(a, UNIT, downsample=2)
    assert half.shape == (26, 192, 192)
    assert half[3, 7, 9] == pytest.approx(full[3, 14:16, 18:20].mean(), rel=1e-5)


def test_augment_is_dihedral_and_deterministic():
    x = np.random.default_rng(0).normal(size=(26, 8, 8)).astype(np.float32)
    a1 = augment(x, np.random.default_rng([1, 2, 3]))
    a2 = augment(x, np.random.default_rng([1, 2, 3]))
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_allclose(np.sort(a1, axis=None), np.sort(x, axis=None))  # same values
    np.testing.assert_allclose(a1.sum((1, 2)), x.sum((1, 2)), rtol=1e-5)       # per channel


def test_norm_stats_use_only_given_ids(tmp_path):
    for i in range(6):
        tifffile.imwrite(tmp_path / f"dark{i}.tif", chip(level=1000, seed=i), compression="zlib")
        tifffile.imwrite(tmp_path / f"bright{i}.tif", chip(level=8000, seed=i), compression="zlib")
    s = fit_norm_stats([f"dark{i}" for i in range(6)], tmp_path, n_chips=4, n_pixels=256, seed=0)
    assert all(0.09 < m < 0.12 for m in s.mean)                  # never sees bright chips
    s2 = fit_norm_stats([f"dark{i}" for i in range(6)], tmp_path, n_chips=4, n_pixels=256, seed=0)
    assert s == s2


# ----------------------------------------------------------------------------- masking

def test_masked_mse_hand_example_and_gradients():
    pred = torch.tensor([[1.0, 0.0], [3.0, 5.0], [0.0, 2.0]], requires_grad=True)
    y = torch.tensor([[0.0, nan], [1.0, nan], [nan, 0.0]])
    loss = masked_mse(pred, y)
    # target 0: ((1-0)^2 + (3-1)^2)/2 = 2.5 ; target 1: (2-0)^2/1 = 4 -> mean 3.25
    assert float(loss.detach()) == pytest.approx(3.25)
    loss.backward()
    g = pred.grad
    assert g[2, 0] == 0 and g[0, 1] == 0 and g[1, 1] == 0   # no gradient from missing labels
    assert g[0, 0] != 0 and g[2, 1] != 0


def test_masked_mse_all_missing_is_zero_with_grad():
    pred = torch.ones(4, 5, requires_grad=True)
    loss = masked_mse(pred, torch.full((4, 5), nan))
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert torch.all(pred.grad == 0)


def test_target_scaler_masks_independently():
    Y = np.array([[1.0, nan], [3.0, 10.0], [nan, 20.0]])
    s = TargetScaler().fit(Y)
    np.testing.assert_allclose(s.mean, [2.0, 15.0])
    z = s.transform(Y)
    assert np.isnan(z[0, 1]) and np.isnan(z[2, 0])
    np.testing.assert_allclose(s.inverse(z)[~np.isnan(Y)], Y[~np.isnan(Y)])
    with pytest.raises(ValueError):
        TargetScaler().fit(np.array([[1.0, nan], [2.0, nan]]))


# ----------------------------------------------------------------------------- synthetic project

@pytest.fixture
def project(tmp_path):
    """12 sites x 5 chips; each chip's B1 level encodes its row number (alignment check)."""
    img = tmp_path / "images"
    img.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for s in range(12):
        for j in range(5):
            i = len(rows)
            sid = f"{rng.integers(16**8):08x}{i:04d}"
            a = chip(level=1000 + 10 * i, seed=i)
            a[..., 0] = 100 + i                      # B1 == 100 + row index everywhere
            tifffile.imwrite(img / f"{sid}.tif", a, compression="zlib")
            rows.append({ID_COL: sid, GROUP_COL: f"site{s:02d}",
                         **{t: float(rng.normal()) for t in TARGETS}, "row": i})
    df = pd.DataFrame(rows)
    df.loc[rng.random(len(df)) < 0.5, "t_ch4"] = nan
    df.loc[rng.random(len(df)) < 0.2, "t_no2"] = nan
    folds = make_folds(df, 3, [0, 1])
    cfg = TrainConfig(image_dir=str(img), run_root=str(tmp_path / "runs"), downsample=8,
                      batch_size=8, num_workers=0, max_epochs=3, patience=10, widths=[4, 8],
                      blocks_per_stage=1, tta=False, norm_n_chips=8, norm_n_pixels=64,
                      n_inner=3, amp="none")
    return df, folds, cfg, img


def test_dataset_aligns_by_sample_id(project):
    df, _, _, img = project
    shuffled = df.sample(frac=1, random_state=3).reset_index(drop=True)
    ds = ChipDataset(shuffled, img, UNIT)
    for i in (0, 7, 31):
        item = ds[i]
        b1 = float(item["x"][0].mean()) * 1e4               # unit stats -> raw reflectance
        assert round(b1) == 100 + shuffled.loc[i, "row"]
        np.testing.assert_allclose(item["y"].numpy(), shuffled.loc[i, TARGETS].to_numpy(float),
                                   equal_nan=True)
        assert int(item["idx"]) == i


def test_dataset_rejects_missing_and_duplicate_ids(project):
    df, _, _, img = project
    with pytest.raises(FileNotFoundError):
        ChipDataset(pd.concat([df, pd.DataFrame({ID_COL: ["nope"]})]), img, UNIT)
    with pytest.raises(ValueError, match="duplicate"):
        ChipDataset(pd.concat([df, df.iloc[:1]]), img, UNIT)


def test_split_isolation(project):
    df, folds, _, _ = project
    for seed in (0, 1):
        for k in range(3):
            s = make_split(df, folds, seed, k, n_inner=3)
            val_expected = set(folds.loc[folds[f"fold_s{seed}"] == k, ID_COL])
            assert set(s.val[ID_COL]) == val_expected
            assert len(s.inner_train) + len(s.holdout) + len(s.val) == len(df)
            sites = [set(getattr(s, n)[GROUP_COL]) for n in ("inner_train", "holdout", "val")]
            assert not (sites[0] & sites[1]) and not (sites[0] & sites[2]) \
                and not (sites[1] & sites[2])
    leaky = FoldSplit(0, 0, df.iloc[:10], df.iloc[5:15], df.iloc[30:40])
    with pytest.raises(AssertionError, match="leakage|overlap"):
        check_split(leaky)


def test_run_uses_inner_train_for_stats_and_predicts_exact_val_ids(project):
    df, folds, cfg, _ = project
    summ = run_fold(cfg, df, folds, 0, 1, log=lambda m: None)
    rd = run_dir(cfg, 0, 1)
    stats = json.loads((rd / "norm_stats.json").read_text())
    assert "inner-train" in stats["fitted_on"]
    s = make_split(df, folds, 0, 1, n_inner=3)
    pv = pd.read_parquet(rd / "preds_val.parquet")
    assert set(pv[ID_COL]) == set(s.val[ID_COL]) and len(pv) == len(s.val)
    assert summ["n_inner_train"] == len(s.inner_train)
    assert np.isfinite(pv.filter(like="pred_").to_numpy()).all()
    # target scaler fitted on inner-train labelled rows only
    np.testing.assert_allclose(summ["target_scaler"]["mean"],
                               s.inner_train[TARGETS].mean().to_numpy(), rtol=1e-5)


def test_outer_val_labels_do_not_affect_training(project):
    df, folds, cfg, _ = project
    a = run_fold(cfg, df, folds, 0, 2, log=lambda m: None)
    pa = pd.read_parquet(run_dir(cfg, 0, 2) / "preds_val.parquet")
    bad = df.copy()
    in_val = folds.set_index(ID_COL).loc[bad[ID_COL], "fold_s0"].to_numpy() == 2
    bad.loc[in_val, TARGETS] = 99.0
    cfg_b = TrainConfig(**{**cfg.__dict__, "run_root": cfg.run_root + "_b"})
    b = run_fold(cfg_b, bad, folds, 0, 2, log=lambda m: None)
    pb = pd.read_parquet(run_dir(cfg_b, 0, 2) / "preds_val.parquet")
    pd.testing.assert_frame_equal(pa, pb)
    assert a["best_epoch"] == b["best_epoch"]


# ----------------------------------------------------------------------------- checkpoints

def test_atomic_save_leaves_old_file_on_failure(tmp_path, monkeypatch):
    p = tmp_path / "x.pt"
    ck.atomic_torch_save({"v": 1}, p)
    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(RuntimeError):
        ck.atomic_torch_save({"v": 2}, p)
    monkeypatch.undo()
    assert ck.load_checkpoint(p)["v"] == 1
    assert [f for f in os.listdir(tmp_path) if f.endswith(".tmp")] == []


def test_resume_reproduces_uninterrupted_run(project):
    df, folds, cfg, _ = project
    straight = TrainConfig(**{**cfg.__dict__, "run_root": cfg.run_root + "_straight"})
    run_fold(straight, df, folds, 1, 0, log=lambda m: None)
    r = run_fold(cfg, df, folds, 1, 0, log=lambda m: None, stop_after_epochs=1)
    assert r["interrupted"]
    assert not (run_dir(cfg, 1, 0) / "done.json").exists()
    logs = []
    run_fold(cfg, df, folds, 1, 0, log=logs.append)
    assert any("resumed at epoch 1" in m for m in logs)
    a = ck.load_checkpoint(run_dir(straight, 1, 0) / "last.pt")
    b = ck.load_checkpoint(run_dir(cfg, 1, 0) / "last.pt")
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=0)
    assert [h["inner_mcrmse"] for h in a["history"]] == [h["inner_mcrmse"] for h in b["history"]]
    pd.testing.assert_frame_equal(pd.read_parquet(run_dir(straight, 1, 0) / "preds_val.parquet"),
                                  pd.read_parquet(run_dir(cfg, 1, 0) / "preds_val.parquet"))
    log = pd.read_csv(run_dir(cfg, 1, 0) / "log.csv")
    assert log.epoch.tolist() == [0, 1, 2]                   # no duplicated epochs after resume


def test_resume_refuses_changed_config_and_skips_done(project):
    df, folds, cfg, _ = project
    run_fold(cfg, df, folds, 0, 0, log=lambda m: None, stop_after_epochs=1)
    changed = TrainConfig(**{**cfg.__dict__, "lr": 0.5})
    with pytest.raises(RuntimeError, match="config"):
        run_fold(changed, df, folds, 0, 0, log=lambda m: None)
    run_fold(cfg, df, folds, 0, 0, log=lambda m: None)
    logs = []
    run_fold(cfg, df, folds, 0, 0, log=logs.append)
    assert logs == ["[seed0 fold0] already complete"]
    workers_only = TrainConfig(**{**cfg.__dict__, "num_workers": 2})
    assert workers_only.hash() == cfg.hash()


def test_aggregate_places_predictions_on_correct_rows(project):
    df, folds, cfg, _ = project
    with pytest.raises(RuntimeError, match="incomplete"):
        aggregate(cfg, df, folds, [0], 3)
    for k in range(3):
        run_fold(cfg, df, folds, 0, k, log=lambda m: None)
    res, runs = aggregate(cfg, df, folds, [0], 3)
    assert len(res.oof) == len(df) and len(runs) == 3
    for k in range(3):
        pv = pd.read_parquet(run_dir(cfg, 0, k) / "preds_val.parquet").set_index(ID_COL)
        o = res.oof.set_index(ID_COL).loc[pv.index]
        np.testing.assert_allclose(o.filter(like="pred_").to_numpy(),
                                   pv.filter(like="pred_").to_numpy())
    assert res.repeat_metrics.loc[0, "n_t_ch4"] == df["t_ch4"].notna().sum()


def test_model_forward_shapes_and_pooling():
    m = ChipCNN(IN_CHANNELS, 5, (8, 16), 1, 0.0).eval()
    out = m(torch.randn(2, IN_CHANNELS, 48, 48))
    assert out.shape == (2, 5)
