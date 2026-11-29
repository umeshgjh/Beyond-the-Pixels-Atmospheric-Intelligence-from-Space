"""Final E9 fit on all labelled training rows + fixed 80/20 E7-E9 test blend.

`fit_two_stage` is E9's per-fold procedure (src/obscura/mtl.py::run_fold) with an explicit
training partition and arbitrary frames to predict:
  stage 1: inner site-grouped holdout (inner fold `holdout_fold` of GroupKFold(n_inner,
           random_state=inner_rs) on the partition); preprocessing + target scaler fitted on
           inner-train; early stopping on the holdout -> best_epoch
  stage 2: preprocessing + target scaler + fresh model re-fitted on the WHOLE partition for
           best_epoch + 1 epochs; predicts the requested frames (e.g. the test set)
Prediction frames are only transformed and predicted after stage 2; they never influence
fitting, scaling, imputation or epoch selection. Tests show that with E9's per-fold seeds this
reproduces E9's outer-fold predictions exactly.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from obscura.cv import fold_col, make_folds
from obscura.data import GROUP_COL, ID_COL, TARGETS
from obscura.models import check_features
from obscura.mtl import (
    MTLConfig,
    MultiTaskMLP,
    _fit_preprocessing,
    _fresh,
    _metrics,
    _predict,
    _train_epochs,
)
from obscura.vision.checkpoint import (
    atomic_torch_save,
    atomic_write_bytes,
    load_checkpoint,
    rng_state,
    set_rng_state,
)
from obscura.vision.dataset import TargetScaler

BLEND_W_E9 = 0.20          # fixed in advance from the OOF analysis; never tuned on test output
BLEND_W_E7 = 1.0 - BLEND_W_E9


def final_inner_rs(seed: int) -> int:
    """Same rule as the final E7 fit (no outer fold exists)."""
    return 1000 * seed


def final_base_seed(seed: int) -> int:
    """Model-init / shuffle seed base for the final fit (E9 per-fold used 10_000*seed + fold)."""
    return 10_000 * seed + 9


def split_partition(part: pd.DataFrame, inner_rs: int, n_inner: int, holdout_fold: int):
    """(inner_train, holdout, partition_in_E9_order) exactly as E9's make_split does it."""
    part = part.reset_index(drop=True)
    inner = make_folds(part, n_inner, [inner_rs])
    hold_ids = set(inner.loc[inner[fold_col(inner_rs)] == holdout_fold, ID_COL])
    is_hold = part[ID_COL].isin(hold_ids).to_numpy()
    inner_train = part[~is_hold].reset_index(drop=True)
    holdout = part[is_hold].reset_index(drop=True)
    if set(inner_train[GROUP_COL]) & set(holdout[GROUP_COL]):
        raise AssertionError("site leakage between inner-train and holdout")
    return inner_train, holdout, pd.concat([inner_train, holdout], ignore_index=True)


def fit_two_stage(cfg: MTLConfig, features: list[str], part: pd.DataFrame, inner_rs: int,
                  base_seed: int, rd: Path, predict_frames: dict[str, pd.DataFrame],
                  device="cpu", log=print, stop_after_epochs: int | None = None) -> dict:
    """Resumable two-stage fit on `part`; returns summary incl. predictions per frame."""
    device = torch.device(device)
    targets = list(TARGETS)
    check_features(features)
    for name, f in predict_frames.items():
        if set(f[ID_COL]) & set(part[ID_COL]):
            raise ValueError(f"prediction frame {name} overlaps the training partition")
    if cfg.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    rd = Path(rd)
    rd.mkdir(parents=True, exist_ok=True)
    chash = cfg.hash()
    budget = {"left": stop_after_epochs}
    t0 = time.time()

    def interrupted():
        if budget["left"] is None:
            return False
        budget["left"] -= 1
        return budget["left"] <= 0

    def check_ck(ck, path):
        if ck["config_hash"] != chash:
            raise RuntimeError(f"{path} config {ck['config_hash']} != {chash}")

    inner_train, holdout, full = split_partition(part, inner_rs, cfg.n_inner, cfg.holdout_fold)

    # ---------------- stage 1
    pre1 = _fit_preprocessing(cfg, features, inner_train, rd / "preprocessor_stage1.pkl")
    sc1 = TargetScaler().fit(inner_train[targets].to_numpy())
    X_tr = torch.from_numpy(pre1.transform(inner_train)).to(device)
    X_ho = torch.from_numpy(pre1.transform(holdout)).to(device)
    Y_tr = torch.from_numpy(sc1.transform(inner_train[targets].to_numpy())).to(device)
    y_ho = holdout[targets].to_numpy(np.float32)
    s1_path, s1_last, s1_best = rd / "stage1.json", rd / "stage1_last.pt", rd / "stage1_best.pt"
    if s1_path.exists():
        stage1 = json.loads(s1_path.read_text())
        if stage1["config_hash"] != chash:
            raise RuntimeError(f"{s1_path} config mismatch")
    else:
        model, opt, sched = _fresh(cfg, pre1.n_out, len(X_tr), base_seed, device)
        start, best, best_epoch, bad, hist = 0, float("inf"), -1, 0, []
        if s1_last.exists():
            ck = load_checkpoint(s1_last)
            check_ck(ck, s1_last)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            start, best, best_epoch, bad, hist = (ck["epoch"] + 1, ck["best"], ck["best_epoch"],
                                                  ck["bad"], ck["history"])
            set_rng_state(ck["rng"])
            log(f"stage 1 resumed at epoch {start}")
        epochs = (e for e in range(start, cfg.max_epochs) if bad < cfg.patience)
        for epoch, loss in _train_epochs(model, opt, sched, X_tr, Y_tr, cfg, epochs,
                                         base_seed * 1000):
            m = _metrics(y_ho, sc1.inverse(_predict(model, X_ho)), targets)
            improved = m["mcrmse"] < best - 1e-6
            if improved:
                best, best_epoch, bad = m["mcrmse"], epoch, 0
                atomic_torch_save({"model": model.state_dict(), "epoch": epoch,
                                   "config_hash": chash}, s1_best)
            else:
                bad += 1
            hist.append({"epoch": epoch, "train_loss": loss, "inner_mcrmse": m["mcrmse"],
                         **{k: v for k, v in m.items() if k.startswith("rmse_")},
                         "improved": improved})
            atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                               "scheduler": sched.state_dict(), "epoch": epoch, "best": best,
                               "best_epoch": best_epoch, "bad": bad, "history": hist,
                               "rng": rng_state(), "config_hash": chash}, s1_last)
            atomic_write_bytes(rd / "log_stage1.csv",
                               pd.DataFrame(hist).to_csv(index=False).encode())
            if interrupted():
                return {"interrupted": True, "stage": 1, "epoch": epoch}
        stage1 = {"config_hash": chash, "best_epoch": best_epoch, "inner_holdout_mcrmse": best,
                  "epochs_completed": len(hist), "n_inner_train": len(inner_train),
                  "n_holdout": len(holdout), "inner_random_state": inner_rs}
        atomic_write_bytes(s1_path, json.dumps(stage1, indent=2).encode())

    # ---------------- stage 2: refit on the whole partition
    n_refit = stage1["best_epoch"] + 1
    pre = _fit_preprocessing(cfg, features, full, rd / "preprocessor_full.pkl")
    sc = TargetScaler().fit(full[targets].to_numpy())
    X_full = torch.from_numpy(pre.transform(full)).to(device)
    Y_full = torch.from_numpy(sc.transform(full[targets].to_numpy())).to(device)
    model, opt, sched = _fresh(cfg, pre.n_out, len(X_full), base_seed + 500_000, device)
    r_last, start, hist = rd / "refit_last.pt", 0, []
    if r_last.exists():
        ck = load_checkpoint(r_last)
        check_ck(ck, r_last)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, hist = ck["epoch"] + 1, ck["history"]
        set_rng_state(ck["rng"])
        log(f"refit resumed at epoch {start}")
    for epoch, loss in _train_epochs(model, opt, sched, X_full, Y_full, cfg,
                                     range(start, n_refit), (base_seed + 500_000) * 1000):
        hist.append({"epoch": epoch, "train_loss": loss})
        atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                           "scheduler": sched.state_dict(), "epoch": epoch, "history": hist,
                           "rng": rng_state(), "config_hash": chash}, r_last)
        atomic_write_bytes(rd / "log_refit.csv", pd.DataFrame(hist).to_csv(index=False).encode())
        if interrupted():
            return {"interrupted": True, "stage": 2, "epoch": epoch}
    if len(hist) != n_refit:
        raise AssertionError(f"refit ran {len(hist)} epochs, expected {n_refit}")
    atomic_torch_save({"model": model.state_dict(), "config_hash": chash,
                       "n_inputs": pre.n_out}, rd / "final_model.pt")
    atomic_write_bytes(rd / "target_scaler.json", json.dumps(sc.state(), indent=2).encode())

    # ---------------- predict requested frames (only now)
    preds = {name: sc.inverse(_predict(model, torch.from_numpy(pre.transform(f)).to(device)))
             for name, f in predict_frames.items()}
    for name, p in preds.items():
        if not np.isfinite(p).all():
            raise ValueError(f"non-finite predictions for {name}")
    return {"best_epoch": stage1["best_epoch"], "epochs_stage1": stage1["epochs_completed"],
            "inner_holdout_mcrmse": stage1["inner_holdout_mcrmse"], "refit_epochs": n_refit,
            "n_partition": len(full), "n_inputs": pre.n_out, "config_hash": chash,
            "inner_random_state": inner_rs, "base_seed": base_seed,
            "target_scaler": sc.state(), "preds": preds,
            "seconds_this_session": round(time.time() - t0, 2)}


def reload_predict(rd: Path, cfg: MTLConfig, frame: pd.DataFrame) -> np.ndarray:
    """Rebuild the final model + preprocessor from disk and predict (reproducibility check)."""
    import pickle

    pre = pickle.loads((Path(rd) / "preprocessor_full.pkl").read_bytes())
    ck = load_checkpoint(Path(rd) / "final_model.pt")
    m = MultiTaskMLP(ck["n_inputs"], len(TARGETS), tuple(cfg.hidden), cfg.head_hidden,
                     cfg.dropout)
    m.load_state_dict(ck["model"])
    sc_state = json.loads((Path(rd) / "target_scaler.json").read_text())
    sc = TargetScaler(sc_state["mean"], sc_state["std"])
    return sc.inverse(_predict(m, torch.from_numpy(pre.transform(frame))))


def blend(e7: pd.DataFrame, e9: pd.DataFrame, sample_sub: pd.DataFrame,
          w_e9: float = BLEND_W_E9) -> pd.DataFrame:
    """w_e7*E7 + w_e9*E9, aligned strictly by sample_id, returned in sample_submission order."""
    for name, d in (("E7", e7), ("E9", e9)):
        if list(d.columns) != [ID_COL, *TARGETS]:
            raise ValueError(f"{name} columns {list(d.columns)}")
        if d[ID_COL].duplicated().any():
            raise ValueError(f"duplicate sample_id in {name}")
        if set(d[ID_COL]) != set(sample_sub[ID_COL]):
            raise ValueError(f"{name} ids differ from sample_submission")
        if not np.isfinite(d[TARGETS].to_numpy(float)).all():
            raise ValueError(f"non-finite values in {name}")
    a = e7.set_index(ID_COL).loc[sample_sub[ID_COL], TARGETS]
    b = e9.set_index(ID_COL).loc[sample_sub[ID_COL], TARGETS]
    out = (1.0 - w_e9) * a + w_e9 * b
    return out.reset_index()[[ID_COL, *TARGETS]]


def clean_own_outputs(out_dir: Path, submission_path: Path, allowed_root: Path,
                      submission_dir: Path, protected: list[Path]) -> None:
    """--force cleanup for the blend pipeline: only its own seeds* dir and e7e9_blend* CSV."""
    import shutil

    out_dir, submission_path = Path(out_dir), Path(submission_path)
    if out_dir.resolve().parent != Path(allowed_root).resolve() or \
            not out_dir.name.startswith("seeds"):
        raise ValueError(f"refusing to delete {out_dir}")
    if submission_path.resolve().parent != Path(submission_dir).resolve() or not (
            submission_path.name.startswith("e7e9_blend") and submission_path.suffix == ".csv"):
        raise ValueError(f"refusing to delete {submission_path}")
    if any(submission_path.resolve() == Path(p).resolve() for p in protected):
        raise ValueError(f"refusing to delete protected file {submission_path}")
    for p in (out_dir, submission_path):
        if p.is_symlink():
            raise ValueError(f"refusing to delete symlink {p}")
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=False)
    submission_path.unlink(missing_ok=True)
