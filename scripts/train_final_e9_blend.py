"""Final E9 (3 seeds, all labelled rows) + fixed 0.80*E7 + 0.20*E9 blended submission.

    uv run --with torch==2.11.0 python scripts/train_final_e9_blend.py
    uv run --with torch==2.11.0 python scripts/train_final_e9_blend.py --force   # redo from scratch

Re-running after an interruption resumes from the per-seed checkpoints. Writes ONLY
  outputs/models/final_e9/seeds0-1-2/   (checkpoints, logs, preprocessors, per-seed and averaged
                                         E9 test predictions, manifest.json written last)
  outputs/submissions/e7e9_blend80_20_seeds0-1-2.csv   (renamed into place only after all checks)
The existing E7 submission is read (hash-verified against its manifest) and never written.
Does not import xgboost (torch + xgboost cannot share a process on macOS). No upload.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from obscura.chip_features import CACHE_PATH, CONFIG_HASH, feature_groups, load_or_extract
from obscura.data import DATA_DIR, ID_COL, PROJECT_ROOT, TARGETS, load_tables
from obscura.final import (
    atomic_write_text,
    build_submission,
    finalize_submission,
    sha256_file,
    validate_submission,
    write_csv,
)
from obscura.final_mtl import (
    BLEND_W_E7,
    BLEND_W_E9,
    blend,
    clean_own_outputs,
    final_base_seed,
    final_inner_rs,
    fit_two_stage,
    reload_predict,
)
from obscura.mtl import MTLConfig

FINAL_ROOT = PROJECT_ROOT / "outputs" / "models" / "final_e9"
SUB_DIR = PROJECT_ROOT / "outputs" / "submissions"
E7_SUB = SUB_DIR / "e7_final_seeds0-1-2.csv"
E7_MANIFEST = PROJECT_ROOT / "outputs" / "models" / "final_e7" / "seeds0-1-2" / "manifest.json"
E9_META = PROJECT_ROOT / "reports" / "cv" / "E9_mtl_cv1_meta.json"
PROTECTED = [PROJECT_ROOT / "outputs" / "oof", PROJECT_ROOT / "reports",
             PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "configs",
             PROJECT_ROOT / "outputs" / "models" / "final_e7", E7_SUB]
CODE = ["src/obscura/final_mtl.py", "src/obscura/mtl.py", "src/obscura/final.py",
        "scripts/train_final_e9_blend.py", "configs/e9_mtl.yaml"]


def protected_hashes() -> dict:
    files = []
    for p in PROTECTED:
        files += [p] if p.is_file() else [f for f in sorted(p.rglob("*")) if f.is_file()]
    return {str(f.relative_to(PROJECT_ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files}


def verified_e7() -> tuple[pd.DataFrame, str]:
    man = json.loads(E7_MANIFEST.read_text())
    sha = sha256_file(E7_SUB)
    if man.get("status") != "success" or sha != man["submission_sha256"]:
        raise AssertionError("E7 submission does not match its successful-run manifest")
    return pd.read_csv(E7_SUB), sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true", help="delete this pipeline's outputs first")
    args = ap.parse_args()
    tag = "seeds" + "-".join(map(str, args.seeds))
    out_dir = FINAL_ROOT / tag
    sub_path = SUB_DIR / f"e7e9_blend80_20_{tag}.csv"
    assert sub_path.resolve() != E7_SUB.resolve()
    done = (out_dir / "manifest.json").exists() or sub_path.exists()
    if args.force:
        clean_own_outputs(out_dir, sub_path, FINAL_ROOT, SUB_DIR, protected=[E7_SUB])
    elif done:
        sys.exit(f"{sub_path.name} or {out_dir}/manifest.json exists; use --force to redo")
    elif out_dir.exists():
        print(f"resuming from checkpoints in {out_dir.relative_to(PROJECT_ROOT)}", flush=True)

    t0 = time.time()
    before = protected_hashes()
    e7, e7_sha = verified_e7()

    train, test, sample_sub, base = load_tables()
    mtime = CACHE_PATH.stat().st_mtime_ns
    chip = load_or_extract(pd.concat([train[ID_COL], test[ID_COL]]).tolist())
    assert CACHE_PATH.stat().st_mtime_ns == mtime, "chip features were re-extracted"
    g = feature_groups([c for c in chip if c != ID_COL])
    features = base + list(dict.fromkeys(g["combined"] + g["combined_unmasked"]))
    data = train.merge(chip, on=ID_COL, how="left", validate="one_to_one")
    te = test.merge(chip, on=ID_COL, how="left", validate="one_to_one")
    assert data[ID_COL].tolist() == train[ID_COL].tolist()
    assert te[ID_COL].tolist() == test[ID_COL].tolist()
    assert not any(t in te for t in TARGETS)

    cfg = MTLConfig.from_yaml(PROJECT_ROOT / "configs" / "e9_mtl.yaml")
    meta = json.loads(E9_META.read_text())
    if meta["config_hash"] != cfg.hash() or meta["features"] != features:
        raise AssertionError("final E9 config/features differ from the validated E9 CV run")

    seed_preds, seeds_detail = {}, []
    for s in args.seeds:
        rd = out_dir / f"seed{s}"
        print(f"seed {s}: two-stage fit on all {len(data)} rows", flush=True)
        summ = fit_two_stage(cfg, features, data, final_inner_rs(s), final_base_seed(s), rd,
                             {"test": te}, device=args.device, log=lambda m: print(m, flush=True))
        p = summ.pop("preds")["test"]
        if not np.array_equal(reload_predict(rd, cfg, te), p):
            raise AssertionError(f"seed {s}: reloaded model does not reproduce predictions")
        write_csv(build_submission(te[ID_COL], p, sample_sub), rd / "test_predictions.csv")
        seed_preds[s] = p
        seeds_detail.append({"seed": s, **{k: v for k, v in summ.items() if k != "target_scaler"},
                             "model_sha256": sha256_file(rd / "final_model.pt"),
                             "preprocessor_sha256": sha256_file(rd / "preprocessor_full.pkl"),
                             "reload_identical": True})
        print(f"seed {s}: best_epoch {summ['best_epoch']} -> refit {summ['refit_epochs']} "
              f"epochs; inner holdout MCRMSE {summ['inner_holdout_mcrmse']:.4f}", flush=True)

    e9 = build_submission(te[ID_COL], np.mean([seed_preds[s] for s in args.seeds], axis=0),
                          sample_sub)
    validate_submission(e9, sample_sub)
    write_csv(e9, out_dir / "final_e9_predictions_averaged.csv")
    blended = blend(e7, e9, sample_sub)
    validate_submission(blended, sample_sub)
    if not np.allclose(blended[TARGETS].to_numpy(),
                       BLEND_W_E7 * e7.set_index(ID_COL).loc[sample_sub[ID_COL], TARGETS].to_numpy()
                       + BLEND_W_E9 * e9[TARGETS].to_numpy(), rtol=0, atol=1e-12):
        raise AssertionError("blend arithmetic check failed")

    def checks():
        after = protected_hashes()
        if after != before:
            raise AssertionError(f"protected files changed: "
                                 f"{[k for k in before if before.get(k) != after.get(k)][:5]}")
        if sha256_file(E7_SUB) != e7_sha:
            raise AssertionError("E7 submission changed")

    sub_sha = finalize_submission(blended, sample_sub, sub_path, checks=[checks])

    stats = {name: {t: {"mean": float(df[t].mean()), "std": float(df[t].std())} for t in TARGETS}
             for name, df in (("E7", e7.set_index(ID_COL).loc[sample_sub[ID_COL]].reset_index()),
                              ("E9", e9), ("blend", blended))}
    corr = {t: float(np.corrcoef(e7.set_index(ID_COL).loc[sample_sub[ID_COL], t], e9[t])[0, 1])
            for t in TARGETS}
    manifest = {
        "status": "success", "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "procedure": "final E9 two-stage (inner site-grouped holdout early stopping, refit on all "
                     "labelled rows for best_epoch+1) x seeds, averaged; blended with final E7",
        "blend_weights": {"E7": BLEND_W_E7, "E9": BLEND_W_E9},
        "blend_weight_source": "fixed in advance from read-only OOF analysis (not tuned on test)",
        "seeds": args.seeds, "inner_random_state_rule": "1000*seed",
        "base_seed_rule": "10000*seed + 9", "e9_config": cfg.__dict__,
        "e9_config_hash": cfg.hash(), "n_features": len(features), "features": features,
        "seeds_detail": seeds_detail, "n_train": len(data), "n_test": len(te),
        "submission_file": str(sub_path.relative_to(PROJECT_ROOT)),
        "submission_sha256": sub_sha,
        "e7_source": str(E7_SUB.relative_to(PROJECT_ROOT)), "e7_source_sha256": e7_sha,
        "e9_average_sha256": sha256_file(out_dir / "final_e9_predictions_averaged.csv"),
        "validation": "passed (1221 rows, columns/order, sample_id order, no duplicates, finite, "
                      "CSV round-trip, blend arithmetic, model reload, protected files incl. E7 "
                      "submission unchanged)",
        "prediction_stats": stats, "corr_e7_e9_test": corr,
        "data_sha256": {f: sha256_file(DATA_DIR / f)
                        for f in ("train.csv", "test.csv", "sample_submission.csv")},
        "chip_cache_sha256": sha256_file(CACHE_PATH), "chip_config_hash": CONFIG_HASH,
        "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in CODE},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "device": args.device, "seconds": round(time.time() - t0, 1),
    }
    atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2, default=str))
    print(f"\nstatus: success\nsubmission: {sub_path.relative_to(PROJECT_ROOT)}\n"
          f"sha256: {sub_sha}\nE7 submission unchanged: {sha256_file(E7_SUB) == e7_sha}")


if __name__ == "__main__":
    main()
