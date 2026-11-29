"""Pre-flight check for E8 on the GPU host. Read-only except an optional JSON report.

    python scripts/check_e8_env.py [--decode-n 50] [--write]

Checks: Python/library versions, CUDA device + bf16, data paths, image coverage, folds hash
(must equal the local Mac value 23886db1ec86), chip decode speed, disk space, a forward/backward
pass of the E8 model at full resolution with the configured batch size (peak VRAM).
"""

import argparse
import importlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
EXPECTED_FOLDS_HASH = "23886db1ec86"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode-n", type=int, default=50)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    rep, problems = {"python": sys.version.split()[0]}, []

    for m in ["numpy", "pandas", "pyarrow", "sklearn", "scipy", "yaml", "tifffile",
              "imagecodecs", "torch", "torchvision", "timm"]:
        try:
            rep[m] = getattr(importlib.import_module(m), "__version__", "?")
        except Exception as e:  # noqa: BLE001
            rep[m] = f"MISSING ({type(e).__name__})"
            if m not in ("torchvision", "timm"):
                problems.append(f"missing module {m}")

    import torch

    from obscura.cv import CVConfig, folds_fingerprint, load_or_create_folds
    from obscura.data import IMAGE_DIR, PROJECT_ROOT, load_tables
    from obscura.vision.channels import IN_CHANNELS, read_chip
    from obscura.vision.model import ChipCNN, count_parameters, masked_mse
    from obscura.vision.train import TrainConfig

    rep["cuda"] = torch.cuda.is_available()
    if rep["cuda"]:
        p = torch.cuda.get_device_properties(0)
        rep["gpu"] = p.name
        rep["vram_gb"] = round(p.total_memory / 2**30, 2)
        rep["bf16"] = torch.cuda.is_bf16_supported()
    else:
        problems.append("CUDA not available")
    rep["cpu_count"] = os.cpu_count()
    rep["disk_free_gb"] = round(shutil.disk_usage(PROJECT_ROOT).free / 2**30, 1)

    train, test, _, _ = load_tables()
    cv = CVConfig.load()
    folds = load_or_create_folds(train, cv, create=False)
    rep["folds_hash"] = folds_fingerprint(folds)
    if rep["folds_hash"] != EXPECTED_FOLDS_HASH:
        problems.append(f"folds hash {rep['folds_hash']} != {EXPECTED_FOLDS_HASH}")
    ids = list(train.sample_id) + list(test.sample_id)
    missing = [s for s in ids if not (IMAGE_DIR / f"{s}.tif").exists()]
    rep["images_expected"], rep["images_missing"] = len(ids), len(missing)
    if missing:
        problems.append(f"{len(missing)} images missing")

    t0 = time.time()
    for s in train.sample_id[: args.decode_n]:
        read_chip(IMAGE_DIR / f"{s}.tif")
    rep["decode_ms_per_chip"] = round(1000 * (time.time() - t0) / args.decode_n, 1)

    cfg = TrainConfig.from_yaml(PROJECT_ROOT / "configs" / "e8_cnn.yaml")
    model = ChipCNN(IN_CHANNELS, 5, tuple(cfg.widths), cfg.blocks_per_stage, cfg.dropout)
    rep["n_parameters"] = count_parameters(model)
    if rep["cuda"]:
        dev = torch.device("cuda")
        model = model.to(dev)
        torch.cuda.reset_peak_memory_stats()
        side = 384 // cfg.downsample
        x = torch.randn(cfg.batch_size, IN_CHANNELS, side, side, device=dev)
        y = torch.randn(cfg.batch_size, 5, device=dev)
        t0 = time.time()
        for _ in range(5):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = masked_mse(model(x), y)
            loss.backward()
        torch.cuda.synchronize()
        rep["train_step_s"] = round((time.time() - t0) / 5, 3)
        rep["peak_vram_gb_batch"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    rep["problems"] = problems
    print(json.dumps(rep, indent=2))
    if args.write:
        out = PROJECT_ROOT / "outputs" / "models" / "E8_env_check.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
