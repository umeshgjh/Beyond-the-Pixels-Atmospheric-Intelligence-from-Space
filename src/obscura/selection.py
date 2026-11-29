"""E7: nested, per-target choice among candidate feature sets (with E4 shrinkage inside).

For every (seed, outer fold), using ONLY the outer training partition:
  for each candidate feature set c:
      fit_nested_shrinkage(...)  -> inner site-grouped OOF, per-target alpha, inner RMSE curve,
                                    refit model on the full outer training partition
  for each target t independently:
      choose c* = argmin_c inner masked RMSE of the *shrunk* inner OOF prediction (at c's alpha)
      outer prediction for t = c*'s refit model, shrunk with c*'s alpha toward the training mean

All candidates share the same inner folds (same inner_seed), so the comparison between them is
paired. Ties go to the earlier candidate (candidates are listed simplest first). Outer validation
rows are only ever passed to predict().
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from obscura.cv import CVResult, assemble_cv_result, iter_splits
from obscura.data import GROUP_COL, ID_COL, TARGETS
from obscura.models import check_features
from obscura.shrinkage import ALPHA_GRID, N_INNER, fit_nested_shrinkage, inner_seed


def choose(inner_rmse: np.ndarray, tol: float = 1e-12) -> int:
    """Index of the lowest inner RMSE; ties (within tol) go to the earliest candidate."""
    best = np.nanmin(inner_rmse)
    return int(np.flatnonzero(inner_rmse <= best + tol)[0])


@dataclass
class SelectionResult:
    selected: CVResult              # shrunk predictions of the per-target selected set
    selected_raw: CVResult          # same models, unshrunk
    candidates: dict[str, CVResult]  # each candidate applied to all targets (shrunk)
    selections: pd.DataFrame        # seed, fold, target, selected, inner_rmse_<c>, alpha_<c>
    importance: pd.DataFrame        # seed, fold, target, feature, gain share (selected models)
    inner_folds: pd.DataFrame
    n_model_fits: int


def nested_feature_set_cv(
    candidates: dict[str, Sequence[str]],
    factory: Callable[[Sequence[str]], Callable[[int], object]],
    train: pd.DataFrame,
    folds: pd.DataFrame,
    seeds: Sequence[int],
    name: str = "E7",
    n_inner: int = N_INNER,
    grid: np.ndarray = ALPHA_GRID,
    targets: Sequence[str] = TARGETS,
    progress: Callable[[str], None] | None = None,
) -> SelectionResult:
    """`factory(features)(seed)` returns a fresh unfitted multi-target model (PerTargetModel)."""
    names = list(candidates)
    for feats in candidates.values():
        check_features(feats)
    train = train.reset_index(drop=True)
    n, T = len(train), len(targets)
    makers = {c: factory(list(f)) for c, f in candidates.items()}

    sel_raw, sel_shr, cand_shr = {}, {}, {c: {} for c in names}
    sel_rows, imp_parts, inner_parts = [], [], []
    n_fits = 0
    for seed in seeds:
        raw = np.full((n, T), np.nan)
        shr = np.full((n, T), np.nan)
        cshr = {c: np.full((n, T), np.nan) for c in names}
        fold_of = np.full(n, -1)
        for k, tr, va in iter_splits(folds, seed, train[ID_COL]):
            fits = {}
            for c in names:
                cols = [ID_COL, GROUP_COL, *candidates[c], *targets]
                fits[c] = fit_nested_shrinkage(train.iloc[tr][cols], candidates[c],
                                               lambda c=c, s=seed: makers[c](s),
                                               inner_seed(seed, k), n_inner, grid, targets)
                n_fits += (n_inner + 1) * T
                Xva = train.iloc[va][list(candidates[c])]
                cshr[c][va] = fits[c].predict(Xva)
                if progress:
                    progress(f"seed {seed} fold {k} candidate {c} done")
            # inner folds are identical across candidates (same inner seed); keep one copy
            first = fits[names[0]].inner_folds
            for c in names[1:]:
                assert first.equals(fits[c].inner_folds), "candidates saw different inner folds"
            inner_parts.append(first.assign(seed=seed, fold=k))

            for j, t in enumerate(targets):
                inner = np.array([fits[c].curve[np.flatnonzero(grid == fits[c].alpha[j])[0], j]
                                  for c in names])
                c_star = names[choose(inner)]
                f = fits[c_star]
                Xva = train.iloc[va][list(candidates[c_star])]
                r = f.predict_raw(Xva)[:, j]
                raw[va, j] = r
                shr[va, j] = f.mean[j] + f.alpha[j] * (r - f.mean[j])
                sel_rows.append({
                    "seed": seed, "fold": k, "target": t, "selected": c_star,
                    "n_features": len(candidates[c_star]),
                    **{f"inner_rmse_{c}": float(v) for c, v in zip(names, inner)},
                    **{f"alpha_{c}": float(fits[c].alpha[j]) for c in names},
                    "alpha_selected": float(f.alpha[j]), "train_mean": float(f.mean[j]),
                })
                if hasattr(f.model, "feature_importance"):
                    imp = f.model.feature_importance()[[t]].rename(columns={t: "gain_share"})
                    imp_parts.append(imp.rename_axis("feature").reset_index().assign(
                        seed=seed, fold=k, target=t, selected=c_star))
            fold_of[va] = k
        sel_raw[seed], sel_shr[seed] = (raw, fold_of), (shr, fold_of.copy())
        for c in names:
            cand_shr[c][seed] = (cshr[c], fold_of.copy())

    return SelectionResult(
        selected=assemble_cv_result(f"{name}_selected_shrunk", train, folds, sel_shr, targets),
        selected_raw=assemble_cv_result(f"{name}_selected_raw", train, folds, sel_raw, targets),
        candidates={c: assemble_cv_result(f"{name}_cand_{c}", train, folds, cand_shr[c], targets)
                    for c in names},
        selections=pd.DataFrame(sel_rows),
        importance=pd.concat(imp_parts, ignore_index=True) if imp_parts else pd.DataFrame(),
        inner_folds=pd.concat(inner_parts, ignore_index=True)[
            ["seed", "fold", ID_COL, GROUP_COL, "inner_fold"]],
        n_model_fits=n_fits,
    )
