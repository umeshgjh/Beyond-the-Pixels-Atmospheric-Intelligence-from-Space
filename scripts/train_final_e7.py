"""Final E7 training on all labelled training rows + test predictions (3-seed average).

    uv run python scripts/train_final_e7.py                 # seeds 0 1 2 (approved Option B)
    uv run python scripts/train_final_e7.py --seeds 0 1 2 --force   # overwrite an existing run

Writes ONLY:
  outputs/models/final_e7/seeds<...>/       per-seed selections, alpha curves, inner folds,
                                            saved boosters, raw/shrunk test predictions, manifest
  outputs/submissions/e7_final_seeds<...>.csv
Verifies that every pre-existing file under outputs/oof, reports/, data/processed and configs/
is byte-identical BEFORE the submission is renamed to its final name; the submission only appears
after all checks pass, and manifest.json (status "success") is written last. No upload.
"""

import argparse
import hashlib
import sys
import time

import pandas as pd

from obscura.chip_features import CACHE_PATH, CONFIG_HASH, feature_groups, load_or_extract
from obscura.data import DATA_DIR, ID_COL, PROJECT_ROOT, load_tables
from obscura.final import build_candidates, clean_previous_outputs, run_final, sha256_file

PROTECTED_DIRS = [PROJECT_ROOT / "outputs" / "oof", PROJECT_ROOT / "reports",
                  PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "configs"]
FINAL_ROOT = PROJECT_ROOT / "outputs" / "models" / "final_e7"
SUBMISSION_DIR = PROJECT_ROOT / "outputs" / "submissions"
CODE_FILES = ["src/obscura/final.py", "src/obscura/selection.py", "src/obscura/shrinkage.py",
              "src/obscura/models.py", "src/obscura/chip_features.py", "src/obscura/cv.py",
              "scripts/train_final_e7.py"]


def protected_hashes() -> dict:
    return {str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for d in PROTECTED_DIRS for p in sorted(d.rglob("*")) if p.is_file()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--force", action="store_true", help="overwrite an existing run directory")
    args = ap.parse_args()
    tag = "seeds" + "-".join(map(str, args.seeds))
    out_dir = FINAL_ROOT / tag
    sub_path = SUBMISSION_DIR / f"e7_final_{tag}.csv"
    if out_dir.exists() or sub_path.exists():
        if not args.force:
            sys.exit(f"{out_dir} or {sub_path} already exists; use --force to overwrite")
        # --force: remove only this script's own previous outputs for the same seed tag;
        # paths are asserted and deletion errors are raised, never ignored
        clean_previous_outputs(out_dir, sub_path, allowed_root=FINAL_ROOT,
                               submission_dir=SUBMISSION_DIR)

    t0 = time.time()
    before = protected_hashes()
    train, test, sample_sub, base = load_tables()

    cache_mtime = CACHE_PATH.stat().st_mtime_ns
    chip = load_or_extract(pd.concat([train[ID_COL], test[ID_COL]]).tolist())
    if CACHE_PATH.stat().st_mtime_ns != cache_mtime:
        raise AssertionError("chip features were re-extracted; expected the cached table")
    groups = feature_groups([c for c in chip if c != ID_COL])
    candidates = build_candidates(base, groups)

    tr = train.merge(chip, on=ID_COL, how="left", validate="one_to_one")
    te = test.merge(chip, on=ID_COL, how="left", validate="one_to_one")
    assert tr[ID_COL].tolist() == train[ID_COL].tolist()
    assert te[ID_COL].tolist() == test[ID_COL].tolist()
    chip_cols = [c for c in chip if c != ID_COL]
    assert not tr[chip_cols].isna().all(axis=1).any() and not te[chip_cols].isna().all(axis=1).any()

    def protected_check() -> None:
        """Runs before the submission is renamed to its final name."""
        after = protected_hashes()
        if before != after:
            changed = [k for k in set(before) | set(after) if before.get(k) != after.get(k)]
            raise AssertionError(f"protected files changed: {changed[:10]}")

    manifest = run_final(
        tr, te, sample_sub, candidates, args.seeds, out_dir, sub_path,
        extra_manifest={
            "data_sha256": {f: sha256_file(DATA_DIR / f)
                            for f in ("train.csv", "test.csv", "sample_submission.csv")},
            "chip_cache": str(CACHE_PATH.relative_to(PROJECT_ROOT)),
            "chip_cache_sha256": sha256_file(CACHE_PATH), "chip_config_hash": CONFIG_HASH,
            "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in CODE_FILES},
            "command": " ".join(sys.argv),
        },
        log=lambda m: print(m, flush=True), protected_check=protected_check)
    print(f"\nsubmission: {sub_path.relative_to(PROJECT_ROOT)} "
          f"(sha256 {manifest['submission_sha256'][:16]})")
    print(f"artifacts:  {out_dir.relative_to(PROJECT_ROOT)}")
    print(f"status: {manifest['status']}; protected files unchanged: {len(before)}; "
          f"total {time.time() - t0:.0f}s")
    print(pd.read_csv(out_dir / "selections_all_seeds.csv")
          [["seed", "target", "selected", "alpha_selected", "inner_rmse_selected"]].to_string(
              index=False))


if __name__ == "__main__":
    main()
