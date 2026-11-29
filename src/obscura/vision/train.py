"""E8 training engine: one (seed, outer fold) run with inner-holdout early stopping, atomic
checkpoints, resumable state, and outer-validation OOF predictions; plus OOF aggregation.

Leakage rules enforced here:
  * outer split = saved folds_v1.csv via iter_splits (sites never cross the split; asserted)
  * early stopping / best-epoch choice uses an INNER site-grouped holdout carved from the outer
    training partition (inner fold `holdout_fold` of the E4 inner-fold rule) - never outer labels
  * normalisation stats and target scaler are fitted on the inner-train rows only
  * outer validation rows are only predicted, after the best epoch has been fixed
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler

from obscura.cv import assemble_cv_result, fold_col, iter_splits, make_folds
from obscura.data import GROUP_COL, ID_COL, PROJECT_ROOT, TARGETS
from obscura.metrics import masked_rmse_per_target
from obscura.shrinkage import inner_seed
from obscura.vision.channels import IN_CHANNELS, NormStats, fit_norm_stats
from obscura.vision.checkpoint import (
    atomic_torch_save,
    atomic_write_bytes,
    load_checkpoint,
    rng_state,
    set_rng_state,
)
from obscura.vision.dataset import ChipDataset, TargetScaler
from obscura.vision.model import ChipCNN, count_parameters, masked_mse

# fields that do not change results (excluded from the config hash used to guard resumes)
NON_RESULT_FIELDS = {"num_workers", "run_root", "image_dir", "log_every"}


@dataclass
class TrainConfig:
    experiment: str = "E8_cnn14"
    image_dir: str = "data/obscura/images"
    run_root: str = "outputs/models/E8_cnn14"
    downsample: int = 1
    batch_size: int = 32
    num_workers: int = 8
    max_epochs: int = 40
    patience: int = 8
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_epochs: int = 1
    grad_clip: float = 1.0
    amp: str = "bf16"                 # "bf16" (CUDA only) or "none"
    widths: list = field(default_factory=lambda: [32, 64, 128, 256])
    blocks_per_stage: int = 2
    dropout: float = 0.3
    tta: bool = True
    norm_n_chips: int = 256
    norm_n_pixels: int = 4096
    n_inner: int = 5
    holdout_fold: int = 0
    deterministic: bool = True
    log_every: int = 0

    @classmethod
    def from_yaml(cls, path: Path, **overrides) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def hash(self) -> str:
        d = {k: v for k, v in asdict(self).items() if k not in NON_RESULT_FIELDS}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    def path(self, attr: str) -> Path:
        p = Path(getattr(self, attr))
        return p if p.is_absolute() else PROJECT_ROOT / p


# ----------------------------------------------------------------------------- splits


@dataclass
class FoldSplit:
    seed: int
    fold: int
    inner_train: pd.DataFrame
    holdout: pd.DataFrame
    val: pd.DataFrame


def make_split(train: pd.DataFrame, folds: pd.DataFrame, seed: int, fold: int,
               n_inner: int = 5, holdout_fold: int = 0) -> FoldSplit:
    """Outer split from the saved folds; inner site-grouped holdout from the training part."""
    train = train.reset_index(drop=True)
    for k, tr, va in iter_splits(folds, seed, train[ID_COL]):
        if k == fold:
            break
    else:
        raise ValueError(f"fold {fold} not found for seed {seed}")
    part, val = train.iloc[tr].reset_index(drop=True), train.iloc[va].reset_index(drop=True)
    inner = make_folds(part, n_inner, [inner_seed(seed, fold)])
    hold_ids = set(inner.loc[inner[fold_col(inner_seed(seed, fold))] == holdout_fold, ID_COL])
    is_hold = part[ID_COL].isin(hold_ids).to_numpy()
    s = FoldSplit(seed, fold, part[~is_hold].reset_index(drop=True),
                  part[is_hold].reset_index(drop=True), val)
    check_split(s)
    return s


def check_split(s: FoldSplit) -> None:
    sets = {n: set(getattr(s, n)[GROUP_COL]) for n in ("inner_train", "holdout", "val")}
    ids = {n: set(getattr(s, n)[ID_COL]) for n in ("inner_train", "holdout", "val")}
    for a, b in (("inner_train", "holdout"), ("inner_train", "val"), ("holdout", "val")):
        if sets[a] & sets[b]:
            raise AssertionError(f"site leakage between {a} and {b}")
        if ids[a] & ids[b]:
            raise AssertionError(f"sample overlap between {a} and {b}")


# ----------------------------------------------------------------------------- helpers


def run_dir(cfg: TrainConfig, seed: int, fold: int) -> Path:
    return cfg.path("run_root") / f"seed{seed}_fold{fold}"


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    atomic_write_bytes(path, buf.getvalue())


def _write_json(obj, path: Path) -> None:
    atomic_write_bytes(path, json.dumps(obj, indent=2, default=str).encode())


def _autocast(cfg: TrainConfig, device: torch.device):
    if cfg.amp == "bf16" and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


def _loader(ds, cfg: TrainConfig, device, shuffle_seed: int | None):
    kw = {"batch_size": cfg.batch_size, "num_workers": cfg.num_workers,
          "pin_memory": device.type == "cuda", "persistent_workers": False}
    if shuffle_seed is None:
        return DataLoader(ds, shuffle=False, **kw)
    g = torch.Generator().manual_seed(shuffle_seed)
    return DataLoader(ds, sampler=RandomSampler(ds, generator=g),
                      drop_last=len(ds) > cfg.batch_size, **kw)


@torch.no_grad()
def predict(model, ds, cfg: TrainConfig, device, tta: bool) -> np.ndarray:
    """Standardised predictions in dataset row order (optionally 8-way dihedral TTA)."""
    model.eval()
    out = np.full((len(ds), len(ds.targets)), np.nan, np.float32)
    views = [(k, f) for k in range(4) for f in (False, True)] if tta else [(0, False)]
    for b in _loader(ds, cfg, device, None):
        x = b["x"].to(device, non_blocking=True)
        acc = 0
        with _autocast(cfg, device):
            for k, f in views:
                v = torch.rot90(x, k, dims=(-2, -1))
                acc = acc + model(torch.flip(v, dims=(-1,)) if f else v).float()
        out[b["idx"].numpy()] = (acc / len(views)).cpu().numpy()
    assert not np.isnan(out).any()
    return out


def lr_lambda(cfg: TrainConfig, steps_per_epoch: int):
    warm = max(1, cfg.warmup_epochs * steps_per_epoch)
    total = max(warm + 1, cfg.max_epochs * steps_per_epoch)

    def f(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / (total - warm))))

    return f


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, targets) -> dict:
    rmse, n = masked_rmse_per_target(y_true, y_pred)
    m = {f"rmse_{t}": float(r) for t, r in zip(targets, rmse)}
    m |= {f"n_{t}": int(k) for t, k in zip(targets, n)}
    m["mcrmse"] = float(np.nanmean(rmse)) if (n > 0).any() else float("nan")
    return m


# ----------------------------------------------------------------------------- one run


def run_fold(cfg: TrainConfig, train: pd.DataFrame, folds: pd.DataFrame, seed: int, fold: int,
             device: torch.device | str = "cpu", resume: bool = True, log=print,
             stop_after_epochs: int | None = None) -> dict:
    """Train/evaluate one (seed, fold). Safe to call repeatedly: resumes from last.pt, or returns
    the saved summary if the run is complete. `stop_after_epochs` simulates an interruption
    (used by tests)."""
    device = torch.device(device)
    targets = list(TARGETS)
    if cfg.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    rd = run_dir(cfg, seed, fold)
    rd.mkdir(parents=True, exist_ok=True)
    chash = cfg.hash()
    done_path = rd / "done.json"
    if done_path.exists():
        done = json.loads(done_path.read_text())
        if done.get("config_hash") != chash:
            raise RuntimeError(f"{rd} finished with a different config ({done.get('config_hash')} "
                               f"!= {chash}); use a new run_root")
        log(f"[seed{seed} fold{fold}] already complete")
        return done

    split = make_split(train, folds, seed, fold, cfg.n_inner, cfg.holdout_fold)
    base_seed = 10_000 * seed + fold
    image_dir = cfg.path("image_dir")

    stats_path = rd / "norm_stats.json"
    if stats_path.exists():
        stats = NormStats.load(stats_path)
    else:
        stats = fit_norm_stats(split.inner_train[ID_COL], image_dir, cfg.norm_n_chips,
                               cfg.norm_n_pixels, seed=base_seed,
                               fitted_on=f"seed{seed}_fold{fold} inner-train")
        atomic_write_bytes(stats_path, json.dumps(asdict(stats), indent=2).encode())
    scaler = TargetScaler().fit(split.inner_train[targets].to_numpy())

    ds_tr = ChipDataset(split.inner_train, image_dir, stats, scaler, targets, augment=True,
                        seed=base_seed, downsample=cfg.downsample)
    ds_ho = ChipDataset(split.holdout, image_dir, stats, scaler, targets,
                        downsample=cfg.downsample)
    ds_va = ChipDataset(split.val, image_dir, stats, scaler, targets, downsample=cfg.downsample)

    torch.manual_seed(base_seed)
    np.random.seed(base_seed % 2**32)
    model = ChipCNN(IN_CHANNELS, len(targets), tuple(cfg.widths), cfg.blocks_per_stage,
                    cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = len(ds_tr) // cfg.batch_size if len(ds_tr) > cfg.batch_size else 1
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg, steps))

    start, best, best_epoch, bad, history = 0, float("inf"), -1, 0, []
    last_path, best_path = rd / "last.pt", rd / "best.pt"
    if resume and last_path.exists():
        ck = load_checkpoint(last_path)
        if ck["config_hash"] != chash:
            raise RuntimeError(f"{last_path} has config {ck['config_hash']} != {chash}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, best, best_epoch, bad = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["bad"]
        history = ck["history"]
        set_rng_state(ck["rng"])
        log(f"[seed{seed} fold{fold}] resumed at epoch {start}")

    t_start = time.time()
    y_ho = split.holdout[targets].to_numpy(np.float32)
    for epoch in range(start, cfg.max_epochs):
        if bad >= cfg.patience:
            break
        model.train()
        ds_tr.set_epoch(epoch)
        tot, nb, t0 = 0.0, 0, time.time()
        for b in _loader(ds_tr, cfg, device, shuffle_seed=base_seed * 1000 + epoch):
            x, y = b["x"].to(device, non_blocking=True), b["y"].to(device, non_blocking=True)
            with _autocast(cfg, device):
                loss = masked_mse(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        pred_ho = scaler.inverse(predict(model, ds_ho, cfg, device, tta=False))
        m = _metrics(y_ho, pred_ho, targets)
        improved = m["mcrmse"] < best - 1e-6
        if improved:
            best, best_epoch, bad = m["mcrmse"], epoch, 0
            atomic_torch_save({"model": model.state_dict(), "epoch": epoch,
                               "config_hash": chash}, best_path)
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": tot / max(nb, 1),
                        "lr": opt.param_groups[0]["lr"], "inner_mcrmse": m["mcrmse"],
                        **{k: v for k, v in m.items() if k.startswith("rmse_")},
                        "improved": improved, "epoch_s": round(time.time() - t0, 2)})
        atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                           "scheduler": sched.state_dict(), "epoch": epoch, "best": best,
                           "best_epoch": best_epoch, "bad": bad, "history": history,
                           "rng": rng_state(), "config_hash": chash}, last_path)
        atomic_write_bytes(rd / "log.csv", pd.DataFrame(history).to_csv(index=False).encode())
        log(f"[seed{seed} fold{fold}] epoch {epoch} loss {tot / max(nb, 1):.4f} "
            f"inner MCRMSE {m['mcrmse']:.4f}{' *' if improved else ''}")
        if stop_after_epochs is not None and epoch - start + 1 >= stop_after_epochs:
            return {"interrupted": True, "epoch": epoch}

    # ---- final: best epoch weights -> predictions (outer val only predicted here)
    model.load_state_dict(load_checkpoint(best_path)["model"])
    pv = scaler.inverse(predict(model, ds_va, cfg, device, cfg.tta))
    ph = scaler.inverse(predict(model, ds_ho, cfg, device, cfg.tta))
    for name, df, p in (("val", split.val, pv), ("holdout", split.holdout, ph)):
        out = pd.DataFrame(p, columns=[f"pred_{t}" for t in targets])
        out.insert(0, "fold", fold)
        out.insert(0, "seed", seed)
        out.insert(0, ID_COL, df[ID_COL].to_numpy())
        _write_parquet(out, rd / f"preds_{name}.parquet")
    summary = {
        "seed": seed, "fold": fold, "config_hash": chash, "best_epoch": best_epoch,
        "epochs_completed": len(history), "inner_holdout_mcrmse_best": best,
        "holdout_metrics_tta": _metrics(y_ho, ph, targets),
        "val_metrics_diagnostic": _metrics(split.val[targets].to_numpy(np.float32), pv, targets),
        "n_inner_train": len(split.inner_train), "n_holdout": len(split.holdout),
        "n_val": len(split.val), "n_sites": {k: int(getattr(split, k)[GROUP_COL].nunique())
                                             for k in ("inner_train", "holdout", "val")},
        "n_parameters": count_parameters(model), "target_scaler": scaler.state(),
        "train_seconds_this_session": round(time.time() - t_start, 1),
        "torch": torch.__version__, "device": str(device),
    }
    _write_json(summary, done_path)
    return summary


# ----------------------------------------------------------------------------- aggregation


def aggregate(cfg: TrainConfig, train: pd.DataFrame, folds: pd.DataFrame, seeds, n_folds: int):
    """Combine per-run outer-validation predictions into one OOF CVResult (requires all runs).

    Verifies each run's predicted ids equal exactly the saved fold's validation ids."""
    train = train.reset_index(drop=True)
    missing = [(s, k) for s in seeds for k in range(n_folds)
               if not (run_dir(cfg, s, k) / "done.json").exists()]
    if missing:
        raise RuntimeError(f"incomplete runs: {missing}")
    pos = pd.Series(np.arange(len(train)), index=train[ID_COL])
    preds, rows = {}, []
    for s in seeds:
        oof = np.full((len(train), len(TARGETS)), np.nan)
        fold_of = np.full(len(train), -1)
        for k, _, va in iter_splits(folds, s, train[ID_COL]):
            rd = run_dir(cfg, s, k)
            p = pd.read_parquet(rd / "preds_val.parquet")
            if set(p[ID_COL]) != set(train[ID_COL].iloc[va]) or p[ID_COL].duplicated().any():
                raise AssertionError(f"{rd}: predicted ids != fold validation ids")
            idx = pos.loc[p[ID_COL]].to_numpy()
            oof[idx] = p[[f"pred_{t}" for t in TARGETS]].to_numpy()
            fold_of[idx] = k
            d = json.loads((rd / "done.json").read_text())
            if d["config_hash"] != cfg.hash():
                raise AssertionError(f"{rd}: config hash mismatch")
            rows.append({"seed": s, "fold": k, "best_epoch": d["best_epoch"],
                         "epochs_completed": d["epochs_completed"],
                         "inner_holdout_mcrmse": d["inner_holdout_mcrmse_best"]})
        preds[s] = (oof, fold_of)
    return assemble_cv_result(cfg.experiment, train, folds, preds), pd.DataFrame(rows)
