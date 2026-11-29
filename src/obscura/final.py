"""Final E7 fit on all labelled training data + test prediction (Option B: 3-seed average).

This applies E7's per-outer-fold step (src/obscura/selection.py) with
    "outer training partition" = all labelled training rows,  "outer validation" = test rows.
For each seed and candidate feature set F0..F5, `fit_nested_shrinkage` runs the E4/E7 inner
site-grouped CV on the training rows only, chooses a per-target alpha, and refits on all rows.
For each target, the candidate with the lowest inner masked RMSE of the shrunk inner OOF
prediction is selected (`selection.choose`, ties -> simpler set), exactly as in E7. Test
predictions = mean + alpha * (raw - mean) with that candidate's refit model. Seeds are averaged
per target. Test labels do not exist and are never used.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from obscura.data import GROUP_COL, ID_COL, TARGETS
from obscura.models import XGB_PARAMS, check_features, xgb_factory
from obscura.selection import choose
from obscura.shrinkage import ALPHA_GRID, N_INNER, NestedShrinkFit, fit_nested_shrinkage

# Must match scripts/run_e7_target_selection.py::CANDIDATE_GROUPS (asserted in tests).
CANDIDATE_GROUPS = {"F0": None, "F1": "dist", "F2": "bright", "F3": "spatial",
                    "F4": "combined", "F5": "combined_unmasked"}
SUBMISSION_COLUMNS = [ID_COL, *TARGETS]


def inner_random_state(seed: int) -> int:
    """E7 used 1000*seed + outer_fold; there is no outer fold in the final fit."""
    return 1000 * seed


def build_candidates(base: Sequence[str], groups: dict[str, list[str]]) -> dict[str, list[str]]:
    cands = {c: list(base) + (list(groups[g]) if g else []) for c, g in CANDIDATE_GROUPS.items()}
    for f in cands.values():
        check_features(f)
        if len(set(f)) != len(f):
            raise ValueError("duplicate feature in candidate set")
    return cands


# ----------------------------------------------------------------------------- one seed


@dataclass
class FinalSeedFit:
    seed: int
    inner_random_state: int
    candidates: dict[str, list[str]]
    fits: dict[str, NestedShrinkFit]
    selections: pd.DataFrame      # one row per target
    curves: pd.DataFrame          # candidate, target, alpha, inner_rmse
    seconds: float

    def selected(self, target: str) -> str:
        return self.selections.set_index("target").loc[target, "selected"]

    def predict(self, test: pd.DataFrame, targets: Sequence[str] = TARGETS):
        """(raw, shrunk) arrays of shape (n_test, n_targets), rows in `test` order."""
        raw = np.full((len(test), len(targets)), np.nan)
        shr = np.full_like(raw, np.nan)
        for j, t in enumerate(targets):
            c = self.selected(t)
            f = self.fits[c]
            r = f.predict_raw(test[self.candidates[c]])[:, j]
            raw[:, j] = r
            shr[:, j] = f.mean[j] + f.alpha[j] * (r - f.mean[j])
        if not np.isfinite(shr).all():
            raise ValueError("non-finite test predictions")
        return raw, shr


def fit_final_seed(
    candidates: dict[str, list[str]],
    train: pd.DataFrame,
    seed: int,
    inner_rs: int,
    factory: Callable[[Sequence[str]], Callable[[int], object]] = xgb_factory,
    n_inner: int = N_INNER,
    grid: np.ndarray = ALPHA_GRID,
    targets: Sequence[str] = TARGETS,
) -> FinalSeedFit:
    """E7 selection + shrinkage on `train` (all labelled rows), refit on all of it."""
    t0 = time.time()
    names = list(candidates)
    train = train.reset_index(drop=True)
    fits = {}
    for c in names:
        cols = [ID_COL, GROUP_COL, *candidates[c], *targets]
        maker = factory(list(candidates[c]))
        fits[c] = fit_nested_shrinkage(train[cols], candidates[c], lambda m=maker: m(seed),
                                       inner_rs, n_inner, grid, targets)
    first = fits[names[0]].inner_folds
    for c in names[1:]:
        assert first.equals(fits[c].inner_folds), "candidates saw different inner folds"

    rows, curve_rows = [], []
    for j, t in enumerate(targets):
        inner = np.array([fits[c].curve[np.flatnonzero(grid == fits[c].alpha[j])[0], j]
                          for c in names])
        c_star = names[choose(inner)]
        f = fits[c_star]
        rows.append({
            "seed": seed, "target": t, "selected": c_star,
            "n_features": len(candidates[c_star]),
            "alpha_selected": float(f.alpha[j]), "train_mean": float(f.mean[j]),
            "inner_rmse_selected": float(inner[names.index(c_star)]),
            "n_labelled": int(f.n_inner_labelled[j]),
            **{f"inner_rmse_{c}": float(v) for c, v in zip(names, inner)},
            **{f"alpha_{c}": float(fits[c].alpha[j]) for c in names},
        })
        for c in names:
            curve_rows += [{"seed": seed, "candidate": c, "target": t, "alpha": float(a),
                            "inner_rmse": float(fits[c].curve[i, j])}
                           for i, a in enumerate(grid)]
    return FinalSeedFit(seed, inner_rs, candidates, fits, pd.DataFrame(rows),
                        pd.DataFrame(curve_rows), time.time() - t0)


# ----------------------------------------------------------------------------- submission


def build_submission(test_ids: Sequence[str], preds: np.ndarray, sample_sub: pd.DataFrame,
                     targets: Sequence[str] = TARGETS) -> pd.DataFrame:
    """Rows keyed by sample_id, re-ordered to sample_submission order."""
    df = pd.DataFrame(np.asarray(preds, float), columns=list(targets))
    df.insert(0, ID_COL, list(test_ids))
    if df[ID_COL].duplicated().any():
        raise ValueError("duplicate sample_id in predictions")
    if set(df[ID_COL]) != set(sample_sub[ID_COL]):
        raise ValueError("prediction ids differ from sample_submission ids")
    out = df.set_index(ID_COL).loc[sample_sub[ID_COL]].reset_index()
    return out[[ID_COL, *targets]]


def validate_submission(sub: pd.DataFrame, sample_sub: pd.DataFrame) -> None:
    """Raise ValueError unless `sub` matches sample_submission exactly in shape/columns/ids and
    all prediction columns are finite numbers."""
    if list(sub.columns) != list(sample_sub.columns):
        raise ValueError(f"columns {list(sub.columns)} != {list(sample_sub.columns)}")
    if len(sub) != len(sample_sub):
        raise ValueError(f"row count {len(sub)} != {len(sample_sub)}")
    if sub[ID_COL].astype(str).tolist() != sample_sub[ID_COL].astype(str).tolist():
        raise ValueError("sample_id order differs from sample_submission")
    if sub[ID_COL].duplicated().any():
        raise ValueError("duplicate sample_id")
    pred_cols = [c for c in sample_sub.columns if c != ID_COL]
    vals = sub[pred_cols]
    if not all(pd.api.types.is_numeric_dtype(vals[c]) for c in pred_cols):
        raise ValueError("non-numeric prediction column")
    if not np.isfinite(vals.to_numpy(float)).all():
        raise ValueError("non-finite prediction values")


# ----------------------------------------------------------------------------- io helpers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_csv(df: pd.DataFrame, path: Path) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    atomic_write_text(path, buf.getvalue())


def save_selected_models(fit: FinalSeedFit, out_dir: Path, targets: Sequence[str] = TARGETS):
    """Save each target's selected XGBoost model (UBJSON, lossless) + its feature list."""
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for t in targets:
        c = fit.selected(t)
        est = fit.fits[c].model.estimators_[t]
        path = out_dir / f"{t}__{c}.ubj"
        est.save_model(path)
        index.append({"target": t, "selected": c, "model_file": path.name,
                      "features": fit.candidates[c], "sha256": sha256_file(path)})
    atomic_write_text(out_dir / "models_index.json", json.dumps(index, indent=2))
    return index


def reload_check(fit: FinalSeedFit, model_dir: Path, test: pd.DataFrame, raw: np.ndarray,
                 targets: Sequence[str] = TARGETS) -> bool:
    """Reload every saved booster and confirm it reproduces the raw test predictions exactly."""
    import xgboost as xgb

    for j, t in enumerate(targets):
        c = fit.selected(t)
        m = xgb.XGBRegressor()
        m.load_model(model_dir / f"{t}__{c}.ubj")
        if not np.array_equal(m.predict(test[fit.candidates[c]]), raw[:, j].astype(np.float32)):
            return False
    return True


def submission_csv_text(sub: pd.DataFrame) -> str:
    """Serialised submission (separate function so tests can simulate a corrupted write)."""
    buf = io.StringIO()
    sub.to_csv(buf, index=False)
    return buf.getvalue()


def finalize_submission(sub: pd.DataFrame, sample_sub: pd.DataFrame, submission_path: Path,
                        checks: Sequence[Callable[[], None]] = (),
                        targets: Sequence[str] = TARGETS) -> str:
    """Write -> re-read -> validate -> extra checks -> atomic rename. Returns the file sha256.

    The CSV only appears under its final name after every check passed; on any failure the
    hidden temporary file is removed and nothing final-looking is left behind.
    """
    submission_path = Path(submission_path)
    submission_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=submission_path.parent, prefix=f".{submission_path.name}.",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(submission_csv_text(sub))
            f.flush()
            os.fsync(f.fileno())
        reread = pd.read_csv(tmp)
        validate_submission(reread, sample_sub)
        if not np.allclose(reread[list(targets)].to_numpy(float),
                           sub[list(targets)].to_numpy(float), rtol=0, atol=1e-12):
            raise ValueError("submission CSV round-trip changed values")
        for check in checks:
            check()
        digest = sha256_file(Path(tmp))
        os.replace(tmp, submission_path)
        return digest
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def clean_previous_outputs(out_dir: Path, submission_path: Path, allowed_root: Path,
                           submission_dir: Path) -> None:
    """--force cleanup: delete exactly this run's directory and submission file, nothing else.

    Refuses paths outside the expected locations, symlinked targets, and never ignores
    deletion errors.
    """
    import shutil

    out_dir, submission_path = Path(out_dir), Path(submission_path)
    allowed_root, submission_dir = Path(allowed_root).resolve(), Path(submission_dir).resolve()
    if out_dir.resolve().parent != allowed_root or not out_dir.name.startswith("seeds"):
        raise ValueError(f"refusing to delete {out_dir}: not a seeds* dir directly under "
                         f"{allowed_root}")
    if submission_path.resolve().parent != submission_dir or not (
            submission_path.name.startswith("e7_final_seeds")
            and submission_path.suffix == ".csv"):
        raise ValueError(f"refusing to delete {submission_path}")
    for p in (out_dir, submission_path):
        if p.is_symlink():
            raise ValueError(f"refusing to delete symlink {p}")
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=False)
    submission_path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- orchestration


def run_final(train: pd.DataFrame, test: pd.DataFrame, sample_sub: pd.DataFrame,
              candidates: dict[str, list[str]], seeds: Sequence[int], out_dir: Path,
              submission_path: Path, factory=xgb_factory, n_inner: int = N_INNER,
              extra_manifest: dict | None = None, log=print,
              protected_check: Callable[[], None] | None = None) -> dict:
    """Fit each seed, predict test, average, validate, and write all artifacts.

    Order of the final steps: in-memory validation -> temporary CSV -> re-read validation and
    round-trip check -> `protected_check()` -> atomic rename to `submission_path` -> averaged
    copy + selections -> manifest.json (written last, status "success"). A manifest therefore
    exists only for a fully successful run.
    """
    out_dir, submission_path = Path(out_dir), Path(submission_path)
    if ID_COL not in test or test[ID_COL].duplicated().any():
        raise ValueError("test frame must have unique sample_id")
    if any(t in test for t in TARGETS):
        raise ValueError("test frame must not contain target columns")
    for c, f in candidates.items():
        missing = [x for x in f if x not in train or x not in test]
        if missing:
            raise ValueError(f"{c}: features missing from train/test: {missing[:5]}")

    seed_preds, seed_summ, all_sel = {}, [], []
    for s in seeds:
        irs = inner_random_state(s)
        log(f"seed {s}: fitting {len(candidates)} candidates (inner random_state {irs})")
        fit = fit_final_seed(candidates, train, s, irs, factory, n_inner)
        raw, shr = fit.predict(test)
        sd = out_dir / f"seed{s}"
        write_csv(fit.selections, sd / "selections.csv")
        write_csv(fit.curves, sd / "inner_alpha_curves.csv")
        write_csv(fit.fits[next(iter(candidates))].inner_folds, sd / "inner_folds.csv")
        models = save_selected_models(fit, sd / "models")
        reload_ok = reload_check(fit, sd / "models", test, raw)
        if not reload_ok:
            raise AssertionError(f"seed {s}: reloaded models do not reproduce predictions")
        for kind, p in (("raw", raw), ("shrunk", shr)):
            write_csv(build_submission(test[ID_COL], p, sample_sub),
                      sd / f"test_predictions_{kind}.csv")
        seed_preds[s] = shr
        all_sel.append(fit.selections)
        seed_summ.append({"seed": s, "inner_random_state": irs, "seconds": round(fit.seconds, 1),
                          "models_reload_identical": reload_ok, "models": models})
        log(f"seed {s}: {fit.seconds:.0f}s; selected "
            f"{dict(zip(fit.selections.target, fit.selections.selected))}")

    avg = np.mean(np.stack([seed_preds[s] for s in seeds]), axis=0)
    sub = build_submission(test[ID_COL], avg, sample_sub)
    validate_submission(sub, sample_sub)
    sub_sha = finalize_submission(sub, sample_sub, submission_path,
                                  checks=[protected_check] if protected_check else [])
    write_csv(sub, out_dir / "final_predictions_averaged.csv")
    sel = pd.concat(all_sel, ignore_index=True)
    write_csv(sel, out_dir / "selections_all_seeds.csv")

    def _corr(u, v):
        return float(np.corrcoef(u, v)[0, 1]) if u.std() > 0 and v.std() > 0 else None

    pred_stats = {}
    for j, t in enumerate(TARGETS):
        cors = [_corr(seed_preds[a][:, j], seed_preds[b][:, j])
                for a in seeds for b in seeds if a < b]
        cors = [c for c in cors if c is not None]
        pred_stats[t] = {"mean": float(avg[:, j].mean()), "std": float(avg[:, j].std()),
                         "min": float(avg[:, j].min()), "max": float(avg[:, j].max()),
                         "inter_seed_corr_min": min(cors) if cors else None,
                         "per_seed_std": {s: float(seed_preds[s][:, j].std()) for s in seeds}}
    import sklearn
    import xgboost

    manifest = {
        "procedure": "E7 per-target nested feature-set selection + E4 shrinkage, fitted on all "
                     "labelled training rows; test predictions averaged over seeds",
        "seeds": list(seeds), "inner_random_state_rule": "1000*seed", "n_inner": n_inner,
        "alpha_grid": ALPHA_GRID.tolist(), "xgb_params": XGB_PARAMS,
        "candidates": candidates, "candidate_groups": CANDIDATE_GROUPS,
        "n_train": len(train), "n_test": len(test),
        "labels_per_target": {t: int(train[t].notna().sum()) for t in TARGETS},
        "status": "success",
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "submission_file": str(submission_path), "submission_sha256": sub_sha,
        "validation": "passed (columns, order, row count, sample_id order, finite, CSV round-trip, "
                      "model reload, protected files unchanged)" if protected_check else
                      "passed (columns, order, row count, sample_id order, finite, CSV round-trip, "
                      "model reload)",
        "prediction_stats": pred_stats, "seeds_detail": seed_summ,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "xgboost": xgboost.__version__,
                     "sklearn": sklearn.__version__},
        **(extra_manifest or {}),
    }
    atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2, default=str))
    return manifest
