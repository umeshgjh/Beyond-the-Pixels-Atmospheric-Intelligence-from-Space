"""E9: multi-task MLP on the tabular + engineered chip features (one shared encoder, five heads).

Reuses (unchanged) E8's site split (`make_split`: outer = folds_v1.csv; inner site-grouped
early-stopping holdout = inner fold 0 of the E4 rule), atomic checkpoint helpers and the masked,
target-balanced loss (`masked_mse`).

Standard two-stage protocol per outer fold (see `run_fold`): stage 1 chooses the number of epochs
on the inner holdout with preprocessing fitted on inner-train; stage 2 re-fits preprocessing and
a fresh model on the full outer-training partition for that many epochs, so outer-fold
predictions come from a model trained on the same rows as E7's outer refits. The outer
validation fold is used only for the final prediction.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import pickle
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from obscura.cv import assemble_cv_result, iter_splits
from obscura.data import ID_COL, PROJECT_ROOT, TARGETS
from obscura.metrics import masked_rmse_per_target
from obscura.models import check_features
from obscura.vision.checkpoint import (
    atomic_torch_save,
    atomic_write_bytes,
    load_checkpoint,
    rng_state,
    set_rng_state,
)
from obscura.vision.dataset import TargetScaler
from obscura.vision.model import count_parameters, masked_mse
from obscura.vision.train import make_split

NON_RESULT_FIELDS = {"run_root"}


@dataclass
class MTLConfig:
    experiment: str = "E9_mtl"
    run_root: str = "outputs/models/E9_mtl"
    hidden: list = field(default_factory=lambda: [256, 128])
    head_hidden: int = 64
    dropout: float = 0.2
    batch_size: int = 256
    max_epochs: int = 300
    patience: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    n_quantiles: int = 1000
    missing_indicators: bool = True
    n_inner: int = 5
    holdout_fold: int = 0
    refit_full: bool = True   # stage 2: refit on full outer-train for best_epoch+1
    deterministic: bool = True

    @classmethod
    def from_yaml(cls, path: Path, **overrides) -> MTLConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def hash(self) -> str:
        d = {k: v for k, v in asdict(self).items() if k not in NON_RESULT_FIELDS}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    def root(self) -> Path:
        p = Path(self.run_root)
        return p if p.is_absolute() else PROJECT_ROOT / p


# ----------------------------------------------------------------------------- preprocessing


class FoldPreprocessor:
    """Train-only: median imputation (+ missing indicators), then quantile -> normal transform."""

    def __init__(self, features: list[str], n_quantiles: int = 1000, indicators: bool = True):
        check_features(features)
        self.features, self.n_quantiles, self.indicators = list(features), n_quantiles, indicators

    def fit(self, df: pd.DataFrame) -> FoldPreprocessor:
        X = df[self.features].to_numpy(np.float64)
        self.median_ = np.nanmedian(X, axis=0)
        self.median_ = np.where(np.isnan(self.median_), 0.0, self.median_)  # all-missing column
        self.ind_cols_ = ([i for i in range(X.shape[1]) if np.isnan(X[:, i]).any()]
                          if self.indicators else [])
        Xi = np.where(np.isnan(X), self.median_, X)
        self.qt_ = QuantileTransformer(n_quantiles=min(self.n_quantiles, len(Xi)),
                                       output_distribution="normal", subsample=10**9,
                                       random_state=0).fit(Xi)
        self.fitted_on_ = sorted(df[ID_COL])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.features].to_numpy(np.float64)
        miss = np.isnan(X)
        Z = self.qt_.transform(np.where(miss, self.median_, X))
        if self.ind_cols_:
            Z = np.hstack([Z, miss[:, self.ind_cols_].astype(np.float64)])
        return Z.astype(np.float32)

    @property
    def n_out(self) -> int:
        return len(self.features) + len(self.ind_cols_)


# ----------------------------------------------------------------------------- model


class MultiTaskMLP(nn.Module):
    """Shared encoder -> one small regression head per target."""

    def __init__(self, n_in: int, n_targets: int = 5, hidden=(256, 128), head_hidden: int = 64,
                 dropout: float = 0.2):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        self.encoder = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(d, head_hidden), nn.GELU(),
                                                  nn.Linear(head_hidden, 1))
                                    for _ in range(n_targets)])

    def forward(self, x):
        z = self.encoder(x)
        return torch.cat([h(z) for h in self.heads], dim=1)


# ----------------------------------------------------------------------------- helpers


def run_dir(cfg: MTLConfig, seed: int, fold: int) -> Path:
    return cfg.root() / f"seed{seed}_fold{fold}"


def _metrics(y, p, targets) -> dict:
    rmse, n = masked_rmse_per_target(y, p)
    m = {f"rmse_{t}": float(r) for t, r in zip(targets, rmse)}
    m |= {f"n_{t}": int(k) for t, k in zip(targets, n)}
    m["mcrmse"] = float(np.nanmean(rmse)) if (n > 0).any() else float("nan")
    return m


def _write_parquet(df, path):
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    atomic_write_bytes(path, buf.getvalue())


@torch.no_grad()
def _predict(model, X: torch.Tensor, batch: int = 4096) -> np.ndarray:
    model.eval()
    return torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)]).cpu().numpy()


# ----------------------------------------------------------------------------- one run


def _train_epochs(model, opt, sched, X, Y, cfg, epochs, shuffle_base):
    """Generator: trains one epoch per iteration and yields (epoch, mean_loss)."""
    for epoch in epochs:
        model.train()
        g = torch.Generator().manual_seed(shuffle_base + epoch)
        perm = torch.randperm(len(X), generator=g).to(X.device)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            loss = masked_mse(model(X[idx]), Y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        yield epoch, tot / nb


def _fresh(cfg, n_in, n_rows, init_seed, device):
    torch.manual_seed(init_seed)
    model = MultiTaskMLP(n_in, len(TARGETS), tuple(cfg.hidden), cfg.head_hidden,
                         cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = math.ceil(n_rows / cfg.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs * steps)
    return model, opt, sched


def _fit_preprocessing(cfg, features, frame, path):
    """Fit (or reload) the fold preprocessor on `frame` only."""
    if path.exists():
        pre = pickle.loads(path.read_bytes())
        if pre.fitted_on_ != sorted(frame[ID_COL]):
            raise RuntimeError(f"{path} was fitted on different rows")
        return pre
    pre = FoldPreprocessor(features, cfg.n_quantiles, cfg.missing_indicators).fit(frame)
    atomic_write_bytes(path, pickle.dumps(pre))
    return pre


def _save_preds(df, p, seed, fold, path):
    out = pd.DataFrame(p, columns=[f"pred_{t}" for t in TARGETS])
    out.insert(0, "fold", fold)
    out.insert(0, "seed", seed)
    out.insert(0, ID_COL, df[ID_COL].to_numpy())
    _write_parquet(out, path)


def run_fold(cfg: MTLConfig, data: pd.DataFrame, features: list[str], folds: pd.DataFrame,
             seed: int, fold: int, device="cpu", resume: bool = True, log=print,
             stop_after_epochs: int | None = None) -> dict:
    """Two-stage training for one (seed, outer fold); resumable at any epoch of either stage.

    Stage 1 (early stopping): preprocessing + target scaler fitted on INNER-TRAIN; train up to
      max_epochs with patience on the inner site-grouped holdout -> best_epoch.
    Stage 2 (refit, if cfg.refit_full): preprocessing + target scaler re-fitted on the FULL
      OUTER-TRAINING partition (inner-train + holdout; never the outer validation fold); a fresh
      model is trained for exactly best_epoch + 1 epochs, with the same hyperparameters and
      learning-rate schedule definition, and predicts the outer validation fold.
    The outer validation fold is touched only by the final predict call.
    `stop_after_epochs` (tests) simulates an interruption after that many epochs in this call.
    """
    device = torch.device(device)
    targets = list(TARGETS)
    check_features(features)
    if cfg.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    rd = run_dir(cfg, seed, fold)
    rd.mkdir(parents=True, exist_ok=True)
    chash = cfg.hash()
    if (rd / "done.json").exists():
        done = json.loads((rd / "done.json").read_text())
        if done["config_hash"] != chash:
            raise RuntimeError(f"{rd} finished with config {done['config_hash']} != {chash}")
        log(f"[seed{seed} fold{fold}] already complete")
        return done

    split = make_split(data, folds, seed, fold, cfg.n_inner, cfg.holdout_fold)
    outer_train = pd.concat([split.inner_train, split.holdout], ignore_index=True)
    assert not set(outer_train[ID_COL]) & set(split.val[ID_COL])
    base_seed = 10_000 * seed + fold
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

    # ------------------------------------------------------------- stage 1: early stopping
    pre1 = _fit_preprocessing(cfg, features, split.inner_train, rd / "preprocessor_stage1.pkl")
    scaler1 = TargetScaler().fit(split.inner_train[targets].to_numpy())
    X_tr = torch.from_numpy(pre1.transform(split.inner_train)).to(device)
    X_ho = torch.from_numpy(pre1.transform(split.holdout)).to(device)
    Y_tr = torch.from_numpy(scaler1.transform(split.inner_train[targets].to_numpy())).to(device)
    y_ho = split.holdout[targets].to_numpy(np.float32)
    s1_path, s1_last, s1_best = rd / "stage1.json", rd / "stage1_last.pt", rd / "stage1_best.pt"

    if s1_path.exists():
        stage1 = json.loads(s1_path.read_text())
        if stage1["config_hash"] != chash:
            raise RuntimeError(f"{s1_path} config mismatch")
    else:
        model, opt, sched = _fresh(cfg, pre1.n_out, len(X_tr), base_seed, device)
        start, best, best_epoch, bad, hist = 0, float("inf"), -1, 0, []
        if resume and s1_last.exists():
            ck = load_checkpoint(s1_last)
            check_ck(ck, s1_last)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            start, best, best_epoch, bad, hist = (ck["epoch"] + 1, ck["best"], ck["best_epoch"],
                                                  ck["bad"], ck["history"])
            set_rng_state(ck["rng"])
            log(f"[seed{seed} fold{fold}] stage 1 resumed at epoch {start}")
        epochs = (e for e in range(start, cfg.max_epochs) if bad < cfg.patience)
        for epoch, loss in _train_epochs(model, opt, sched, X_tr, Y_tr, cfg, epochs,
                                         base_seed * 1000):
            m = _metrics(y_ho, scaler1.inverse(_predict(model, X_ho)), targets)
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
        # honest holdout predictions from the stage-1 best model (holdout unseen in training)
        m1 = MultiTaskMLP(pre1.n_out, len(targets), tuple(cfg.hidden), cfg.head_hidden,
                          cfg.dropout).to(device)
        m1.load_state_dict(load_checkpoint(s1_best)["model"])
        _save_preds(split.holdout, scaler1.inverse(_predict(m1, X_ho)), seed, fold,
                    rd / "preds_holdout_stage1.parquet")
        stage1 = {"config_hash": chash, "best_epoch": best_epoch, "inner_holdout_mcrmse": best,
                  "epochs_completed": len(hist)}
        atomic_write_bytes(s1_path, json.dumps(stage1, indent=2).encode())

    # ------------------------------------------------------------- stage 2: refit on outer-train
    if cfg.refit_full:
        n_refit = stage1["best_epoch"] + 1
        pre = _fit_preprocessing(cfg, features, outer_train, rd / "preprocessor_full.pkl")
        scaler = TargetScaler().fit(outer_train[targets].to_numpy())
        X_full = torch.from_numpy(pre.transform(outer_train)).to(device)
        Y_full = torch.from_numpy(scaler.transform(outer_train[targets].to_numpy())).to(device)
        model, opt, sched = _fresh(cfg, pre.n_out, len(X_full), base_seed + 500_000, device)
        r_last, start, hist = rd / "refit_last.pt", 0, []
        if resume and r_last.exists():
            ck = load_checkpoint(r_last)
            check_ck(ck, r_last)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            start, hist = ck["epoch"] + 1, ck["history"]
            set_rng_state(ck["rng"])
            log(f"[seed{seed} fold{fold}] refit resumed at epoch {start}")
        for epoch, loss in _train_epochs(model, opt, sched, X_full, Y_full, cfg,
                                         range(start, n_refit), (base_seed + 500_000) * 1000):
            hist.append({"epoch": epoch, "train_loss": loss})
            atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                               "scheduler": sched.state_dict(), "epoch": epoch,
                               "history": hist, "rng": rng_state(), "config_hash": chash},
                              r_last)
            atomic_write_bytes(rd / "log_refit.csv",
                               pd.DataFrame(hist).to_csv(index=False).encode())
            if interrupted():
                return {"interrupted": True, "stage": 2, "epoch": epoch}
        if len(hist) != n_refit:
            raise AssertionError(f"refit ran {len(hist)} epochs, expected {n_refit}")
        final_model, final_pre, final_scaler = model, pre, scaler
        fitted_on = "outer-train (inner-train + holdout)"
    else:
        final_model = MultiTaskMLP(pre1.n_out, len(targets), tuple(cfg.hidden), cfg.head_hidden,
                                   cfg.dropout).to(device)
        final_model.load_state_dict(load_checkpoint(s1_best)["model"])
        final_pre, final_scaler, n_refit = pre1, scaler1, 0
        fitted_on = "inner-train only (stage-1 best model)"

    # ------------------------------------------------------------- outer validation: predict once
    X_va = torch.from_numpy(final_pre.transform(split.val)).to(device)
    pv = final_scaler.inverse(_predict(final_model, X_va))
    _save_preds(split.val, pv, seed, fold, rd / "preds_val.parquet")
    summary = {
        "seed": seed, "fold": fold, "config_hash": chash,
        "best_epoch": stage1["best_epoch"], "epochs_stage1": stage1["epochs_completed"],
        "inner_holdout_mcrmse_best": stage1["inner_holdout_mcrmse"],
        "refit_full": cfg.refit_full, "refit_epochs": n_refit, "final_model_fitted_on": fitted_on,
        "final_preprocessor_rows": len(final_pre.fitted_on_),
        "val_metrics_diagnostic": _metrics(split.val[targets].to_numpy(np.float32), pv, targets),
        "n_inputs": final_pre.n_out, "n_missing_indicators": len(final_pre.ind_cols_),
        "outer_train_label_counts": {t: int(outer_train[t].notna().sum()) for t in targets},
        "n_inner_train": len(split.inner_train), "n_holdout": len(split.holdout),
        "n_outer_train": len(outer_train), "n_val": len(split.val),
        "n_parameters": count_parameters(final_model), "target_scaler": final_scaler.state(),
        "seconds_this_session": round(time.time() - t0, 2), "device": str(device),
        "torch": torch.__version__,
    }
    if device.type == "cuda":
        summary["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    atomic_write_bytes(rd / "done.json", json.dumps(summary, indent=2, default=str).encode())
    return summary


def aggregate(cfg: MTLConfig, data: pd.DataFrame, folds: pd.DataFrame, seeds, n_folds: int):
    """OOF CVResult from all runs; checks ids == fold validation ids and config hashes."""
    data = data.reset_index(drop=True)
    missing = [(s, k) for s in seeds for k in range(n_folds)
               if not (run_dir(cfg, s, k) / "done.json").exists()]
    if missing:
        raise RuntimeError(f"incomplete runs: {missing}")
    pos = pd.Series(np.arange(len(data)), index=data[ID_COL])
    preds, rows = {}, []
    for s in seeds:
        oof = np.full((len(data), len(TARGETS)), np.nan)
        fold_of = np.full(len(data), -1)
        for k, _, va in iter_splits(folds, s, data[ID_COL]):
            rd = run_dir(cfg, s, k)
            p = pd.read_parquet(rd / "preds_val.parquet")
            if set(p[ID_COL]) != set(data[ID_COL].iloc[va]) or p[ID_COL].duplicated().any():
                raise AssertionError(f"{rd}: predicted ids != fold validation ids")
            d = json.loads((rd / "done.json").read_text())
            if d["config_hash"] != cfg.hash():
                raise AssertionError(f"{rd}: config hash mismatch")
            idx = pos.loc[p[ID_COL]].to_numpy()
            oof[idx] = p[[f"pred_{t}" for t in TARGETS]].to_numpy()
            fold_of[idx] = k
            rows.append({"seed": s, "fold": k, "best_epoch": d["best_epoch"],
                         "inner_holdout_mcrmse": d["inner_holdout_mcrmse_best"]})
        preds[s] = (oof, fold_of)
    return assemble_cv_result(cfg.experiment, data, folds, preds), pd.DataFrame(rows)

