"""Reproducible site-grouped cross-validation.

Folds: repeated GroupKFold on `site_key` (one shuffled repeat per seed), keyed by `sample_id`
and saved to disk once, so every model is evaluated on exactly the same splits.

Models follow a minimal protocol: ``fit(X, Y)`` where Y is a DataFrame of the five targets that
may contain NaN (missing labels), and ``predict(X)`` returning an (n_rows, 5) array in TARGETS
order. Any fitted preprocessing must happen inside ``fit`` so it only sees the training fold.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold

from obscura.data import GROUP_COL, ID_COL, PROJECT_ROOT, TARGETS
from obscura.metrics import score_frame

CV_CONFIG = PROJECT_ROOT / "configs" / "cv.yaml"


# ----------------------------------------------------------------------------- folds


@dataclass(frozen=True)
class CVConfig:
    version: int
    group_col: str
    n_splits: int
    seeds: tuple[int, ...]
    folds_path: Path

    @classmethod
    def load(cls, path: Path = CV_CONFIG) -> CVConfig:
        raw = yaml.safe_load(Path(path).read_text())
        return cls(
            version=int(raw["version"]),
            group_col=raw["group_col"],
            n_splits=int(raw["n_splits"]),
            seeds=tuple(int(s) for s in raw["seeds"]),
            folds_path=PROJECT_ROOT / raw["folds_path"],
        )


def fold_col(seed: int) -> str:
    return f"fold_s{seed}"


def make_folds(
    df: pd.DataFrame,
    n_splits: int,
    seeds: Sequence[int],
    group_col: str = GROUP_COL,
    id_col: str = ID_COL,
) -> pd.DataFrame:
    """Assign each row a validation fold per seed. Output is sorted by id and independent of
    the input row order (GroupKFold works on sorted unique groups)."""
    if df[id_col].duplicated().any():
        raise ValueError(f"duplicate {id_col} values")
    if df[group_col].isna().any():
        raise ValueError(f"missing {group_col} values")
    base = df[[id_col, group_col]].sort_values(id_col, kind="stable").reset_index(drop=True)
    groups = base[group_col].to_numpy()
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f"need at least {n_splits} groups")
    for seed in seeds:
        fold = np.full(len(base), -1, dtype=int)
        gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for k, (_, val_idx) in enumerate(gkf.split(base, groups=groups)):
            fold[val_idx] = k
        assert (fold >= 0).all()
        base[fold_col(seed)] = fold
    return base


def folds_fingerprint(folds: pd.DataFrame) -> str:
    """Short hash of the fold assignment, logged next to every CV result."""
    csv = folds.sort_values(ID_COL).to_csv(index=False).encode()
    return hashlib.sha256(csv).hexdigest()[:12]


def load_or_create_folds(
    train: pd.DataFrame, cfg: CVConfig | None = None, *, create: bool = True
) -> pd.DataFrame:
    """Load the saved folds (the source of truth), creating them on first use.

    The saved file is validated against `train` so a stale or mismatched file fails loudly.
    """
    cfg = cfg or CVConfig.load()
    path = cfg.folds_path
    if path.exists():
        folds = pd.read_csv(path)
    elif create:
        folds = make_folds(train, cfg.n_splits, cfg.seeds, cfg.group_col)
        path.parent.mkdir(parents=True, exist_ok=True)
        folds.to_csv(path, index=False)
    else:
        raise FileNotFoundError(path)
    validate_folds(folds, train, cfg)
    return folds


def validate_folds(folds: pd.DataFrame, train: pd.DataFrame, cfg: CVConfig) -> None:
    """Raise if folds do not cover `train` exactly or if any site leaks across a split."""
    if set(folds[ID_COL]) != set(train[ID_COL]) or len(folds) != len(train):
        raise ValueError("folds do not match the training ids")
    merged = folds.merge(train[[ID_COL, cfg.group_col]], on=ID_COL, suffixes=("", "_train"))
    if not (merged[cfg.group_col] == merged[f"{cfg.group_col}_train"]).all():
        raise ValueError("folds file has a different site assignment than train")
    for seed in cfg.seeds:
        col = fold_col(seed)
        if col not in folds:
            raise ValueError(f"missing column {col}")
        if set(folds[col].unique()) != set(range(cfg.n_splits)):
            raise ValueError(f"{col} does not contain folds 0..{cfg.n_splits - 1}")
        if (folds.groupby(cfg.group_col)[col].nunique() > 1).any():
            raise ValueError(f"{col}: a site is split across folds")


def iter_splits(folds: pd.DataFrame, seed: int, ids: pd.Series):
    """Yield (fold, train_idx, val_idx) as positional indices into `ids`."""
    fold_of = folds.set_index(ID_COL)[fold_col(seed)].reindex(ids.to_numpy()).to_numpy()
    if np.isnan(fold_of.astype(float)).any():
        raise ValueError("some ids have no fold assignment")
    for k in sorted(np.unique(fold_of)):
        yield int(k), np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)


# ----------------------------------------------------------------------------- evaluation


class MultiTargetModel(Protocol):
    def fit(self, X: pd.DataFrame, Y: pd.DataFrame) -> MultiTargetModel: ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass
class CVResult:
    name: str
    folds_hash: str
    fold_metrics: pd.DataFrame  # one row per (seed, fold)
    repeat_metrics: pd.DataFrame  # pooled OOF score per seed
    oof: pd.DataFrame  # sample_id, seed, fold, pred_<target>
    importance: pd.DataFrame | None = None  # seed, fold, feature, <target> gain share

    def summary(self) -> pd.DataFrame:
        """Overall metrics: pooled-OOF (mean/std over repeats) and fold-level (mean/std)."""
        cols = [c for c in self.fold_metrics if c.startswith("rmse_")] + ["mcrmse"]
        return pd.DataFrame(
            {
                "oof_mean": self.repeat_metrics[cols].mean(),
                "oof_std_over_seeds": self.repeat_metrics[cols].std(ddof=0),
                "fold_mean": self.fold_metrics[cols].mean(),
                "fold_std": self.fold_metrics[cols].std(ddof=0),
                "fold_min": self.fold_metrics[cols].min(),
                "fold_max": self.fold_metrics[cols].max(),
            }
        )


def cross_validate(
    model_factory: Callable[[], MultiTargetModel],
    train: pd.DataFrame,
    features: Sequence[str],
    folds: pd.DataFrame,
    seeds: Sequence[int],
    name: str = "model",
    targets: Sequence[str] = TARGETS,
    seeded_factory: bool = False,
) -> CVResult:
    """Fit a fresh model per (seed, fold), collect OOF predictions and masked metrics.

    With seeded_factory=True the factory is called as model_factory(seed), so the model's own
    randomness follows the CV repeat.
    """
    forbidden = {GROUP_COL, ID_COL, *targets}.intersection(features)
    if forbidden:
        raise ValueError(f"forbidden columns used as features: {sorted(forbidden)}")
    train = train.reset_index(drop=True)
    X, Y, ids = train[list(features)], train[list(targets)], train[ID_COL]
    preds, imp_parts = {}, []

    for seed in seeds:
        oof = np.full((len(train), len(targets)), np.nan)
        fold_of = np.full(len(train), -1)
        for k, tr, va in iter_splits(folds, seed, ids):
            model = (model_factory(seed) if seeded_factory else model_factory())
            model = model.fit(X.iloc[tr], Y.iloc[tr])
            if hasattr(model, "feature_importance"):
                imp = model.feature_importance().rename_axis("feature").reset_index()
                imp.insert(0, "fold", k)
                imp.insert(0, "seed", seed)
                imp_parts.append(imp)
            pred = np.asarray(model.predict(X.iloc[va]), dtype=float)
            if pred.shape != (len(va), len(targets)):
                raise ValueError(f"predict returned {pred.shape}, expected {(len(va), len(targets))}")
            oof[va], fold_of[va] = pred, k
        preds[seed] = (oof, fold_of)

    importance = pd.concat(imp_parts, ignore_index=True) if imp_parts else None
    return assemble_cv_result(name, train, folds, preds, targets, importance)


def assemble_cv_result(
    name: str,
    train: pd.DataFrame,
    folds: pd.DataFrame,
    preds: dict[int, tuple[np.ndarray, np.ndarray]],
    targets: Sequence[str] = TARGETS,
    importance: pd.DataFrame | None = None,
) -> CVResult:
    """Score OOF predictions. `preds[seed] = (oof (n, n_targets), fold_of (n,))`, rows aligned
    with `train` (index reset)."""
    train = train.reset_index(drop=True)
    Y, ids = train[list(targets)], train[ID_COL]
    pred_cols = [f"pred_{t}" for t in targets]
    fold_rows, repeat_rows, oof_parts = [], [], []
    for seed, (oof, fold_of) in preds.items():
        if np.isnan(oof).any() or (fold_of < 0).any():
            raise ValueError(f"seed {seed}: incomplete OOF predictions")
        for k in sorted(np.unique(fold_of)):
            va = np.flatnonzero(fold_of == k)
            m = score_frame(Y.iloc[va], pd.DataFrame(oof[va], columns=list(targets)), targets)
            fold_rows.append({"seed": seed, "fold": int(k), "n_rows": len(va),
                              "n_sites": train[GROUP_COL].iloc[va].nunique(), **m})
        m = score_frame(Y, pd.DataFrame(oof, columns=list(targets)), targets)
        repeat_rows.append({"seed": seed, **m})
        part = pd.DataFrame(oof, columns=pred_cols)
        part.insert(0, "fold", fold_of)
        part.insert(0, "seed", seed)
        part.insert(0, ID_COL, ids.to_numpy())
        oof_parts.append(part)

    def _frame(rows):
        df = pd.DataFrame(rows)
        int_cols = [c for c in df if c.startswith("n_")]
        return df.astype({c: int for c in int_cols})

    return CVResult(
        name=name,
        folds_hash=folds_fingerprint(folds),
        fold_metrics=_frame(fold_rows),
        repeat_metrics=_frame(repeat_rows),
        oof=pd.concat(oof_parts, ignore_index=True),
        importance=importance,
    )


OOF_DIR = PROJECT_ROOT / "outputs" / "oof"
CV_REPORT_DIR = PROJECT_ROOT / "reports" / "cv"


def save_cv_result(res: CVResult, cfg: CVConfig, extra_meta: dict | None = None) -> str:
    """Write OOF parquet, fold metrics, per-seed pooled metrics, summary and meta. Returns tag."""
    import json

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    CV_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{res.name}_cv{cfg.version}"
    res.oof.to_parquet(OOF_DIR / f"{tag}_oof.parquet", index=False)
    res.fold_metrics.to_csv(CV_REPORT_DIR / f"{tag}_fold_metrics.csv", index=False)
    res.repeat_metrics.to_csv(CV_REPORT_DIR / f"{tag}_pooled_metrics.csv", index=False)
    summary = res.summary()
    summary.to_csv(CV_REPORT_DIR / f"{tag}_summary.csv")
    if res.importance is not None:
        res.importance.to_csv(CV_REPORT_DIR / f"{tag}_importance.csv", index=False)
    meta = {"model": res.name, "cv_version": cfg.version, "folds_hash": res.folds_hash,
            "n_splits": cfg.n_splits, "seeds": list(cfg.seeds),
            "oof_mcrmse_mean": float(summary.loc["mcrmse", "oof_mean"])} | (extra_meta or {})
    (CV_REPORT_DIR / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return tag
