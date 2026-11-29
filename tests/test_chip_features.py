"""E6 chip features: determinism, masking, alignment, missing images, validity."""

import json

import numpy as np
import pandas as pd
import pytest
import tifffile

from obscura import chip_features as cf
from obscura.data import DATA_DIR, ID_COL, load_tables

SCALE = 1e-4


def synth_chip(seed=0, b12=2000, b11=2400):
    """Uniform clear chip with mild noise (DN)."""
    rng = np.random.default_rng(seed)
    a = np.zeros(cf.CHIP_SHAPE, np.uint16)
    a[..., :12] = rng.integers(1500, 2500, size=(384, 384, 12))
    a[..., cf.B11_IDX] = b11 + rng.integers(-50, 50, size=(384, 384))
    a[..., cf.B12_IDX] = b12 + rng.integers(-50, 50, size=(384, 384))
    a[..., cf.SCL_IDX] = 5   # bare
    a[..., cf.CLD_IDX] = 0
    return a


def write(tmp_path, sid, a):
    tifffile.imwrite(tmp_path / f"{sid}.tif", a)


# ----------------------------------------------------------------------------- masking

def test_mask_definitions():
    a = synth_chip()
    a[0, 0, :12] = 0                    # nodata
    a[1, 1, cf.CLD_IDX] = 40            # cloud prob at threshold -> not clear
    a[2, 2, cf.SCL_IDX] = 3             # shadow
    a[3, 3, cf.SCL_IDX] = 9             # cloud high
    a[4, 4, cf.SCL_IDX] = 1             # saturated/defective: deliberately kept as clear
    valid, clear = cf.masks(a)
    assert not valid[0, 0] and valid[1, 1]
    assert not clear[1, 1] and not clear[2, 2] and not clear[3, 3] and clear[4, 4]
    assert clear.sum() == 384 * 384 - 4


def test_masked_stats_ignore_cloud_but_unmasked_see_it():
    a = synth_chip()
    a[:50, :50, cf.B12_IDX] = 9000      # bright cloud block in B12
    a[:50, :50, cf.CLD_IDX] = 90
    f = cf.chip_features(a)
    assert f["dist_b12_clr_max"] < 0.3 and f["dist_b12_all_max"] == pytest.approx(0.9)
    assert f["bright_b12_ge0.8_frac_clr"] == 0 and f["bright_b12_ge0.8_frac_all"] > 0


def test_fully_cloudy_chip_gives_nan_masked_features_not_errors():
    a = synth_chip()
    a[..., cf.CLD_IDX] = 100
    f = cf.chip_features(a)
    assert f["px_clear_frac"] == 0
    assert np.isnan(f["dist_b12_clr_mean"]) and np.isnan(f["bright_b12_ge0.4_frac_clr"])
    assert np.isfinite(f["dist_b12_all_mean"])


# ----------------------------------------------------------------------------- features

def test_hotspot_candidates_regions_and_concentration():
    a = synth_chip()
    # two separate 3x3 SWIR-anomaly blobs near the centre (B12=1.0, B11=0.5 -> ratio 2)
    for y, x in ((180, 180), (200, 220)):
        a[y:y + 3, x:x + 3, cf.B12_IDX] = 10000
        a[y:y + 3, x:x + 3, cf.B11_IDX] = 5000
    # a bright-but-not-anomalous block (ratio < 1.2): B12 1.3, B11 1.4
    a[10:14, 10:14, cf.B12_IDX] = 13000
    a[10:14, 10:14, cf.B11_IDX] = 14000
    f = cf.chip_features(a)
    assert f["bright_hot_count_all"] == 18
    assert f["spat_hot_nregions"] == 2 and f["spat_hot_largest_px"] == 9
    assert f["spat_b12bright_nregions"] == 1 and f["spat_b12bright_largest_px"] == 16
    assert f["spat_b12bright_central_share"] == 0.0  # the B12>=1.2 block is in the corner
    assert f["bright_hot_clear_share"] == 1.0


def test_distribution_stats_match_numpy():
    a = synth_chip(seed=3)
    _, clear = cf.masks(a)
    v = a[..., cf.B12_IDX][clear].astype(float) * SCALE
    f = cf.chip_features(a)
    assert f["dist_b12_clr_mean"] == pytest.approx(v.mean())
    assert f["dist_b12_clr_p99"] == pytest.approx(np.percentile(v, 99))
    assert f["dist_b12_clr_iqr"] == pytest.approx(np.subtract(*np.percentile(v, [75, 25])))


def test_ratio_only_where_b11_valid():
    a = synth_chip()
    a[..., cf.B11_IDX] = 50        # B11 = 0.005 < 0.01 everywhere -> ratio undefined
    f = cf.chip_features(a)
    assert np.isnan(f["dist_ratio_clr_p50"]) and f["bright_hot_count_all"] == 0


def test_validate_rejects_bad_tables():
    good = pd.DataFrame({ID_COL: ["a", "b"], "x_frac": [0.1, 0.2]})
    cf.validate(good)
    with pytest.raises(ValueError, match="duplicate"):
        cf.validate(pd.DataFrame({ID_COL: ["a", "a"], "x_frac": [0.1, 0.2]}))
    with pytest.raises(ValueError, match="infinite"):
        cf.validate(pd.DataFrame({ID_COL: ["a"], "x": [np.inf]}))
    with pytest.raises(ValueError, match="outside"):
        cf.validate(pd.DataFrame({ID_COL: ["a"], "x_frac": [1.5]}))


# ----------------------------------------------------------------------------- engineering

def test_extract_deterministic_sorted_and_aligned(tmp_path):
    for i, sid in enumerate(["c3", "a1", "b2"]):
        write(tmp_path, sid, synth_chip(seed=i))
    d1 = cf.extract(["c3", "a1", "b2"], image_dir=tmp_path, workers=3)
    d2 = cf.extract(["b2", "c3", "a1"], image_dir=tmp_path, workers=1)
    pd.testing.assert_frame_equal(d1, d2)
    assert d1[ID_COL].tolist() == ["a1", "b2", "c3"]
    # row content belongs to its own image
    single = cf.chip_features(synth_chip(seed=2))  # seed 2 was written as "b2"
    row = d1.set_index(ID_COL).loc["b2"]
    assert row["dist_b12_clr_mean"] == pytest.approx(single["dist_b12_clr_mean"])


def test_missing_image_and_duplicates_raise(tmp_path):
    write(tmp_path, "a1", synth_chip())
    with pytest.raises(FileNotFoundError):
        cf.extract(["a1", "zz"], image_dir=tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        cf.extract(["a1", "a1"], image_dir=tmp_path)


def test_wrong_chip_shape_rejected(tmp_path):
    tifffile.imwrite(tmp_path / "bad.tif", np.zeros((10, 10, 14), np.uint16))
    with pytest.raises(ValueError, match="unexpected chip"):
        cf.read_chip("bad", tmp_path)


def test_cache_roundtrip_and_invalidation(tmp_path):
    for i, sid in enumerate(["a1", "b2"]):
        write(tmp_path, sid, synth_chip(seed=i))
    path, cfg = tmp_path / "f.parquet", tmp_path / "f.json"
    d1 = cf.load_or_extract(["a1", "b2"], path, cfg, image_dir=tmp_path, workers=1)
    assert json.loads(cfg.read_text())["config_hash"] == cf.CONFIG_HASH
    mtime = path.stat().st_mtime_ns
    d2 = cf.load_or_extract(["b2"], path, cfg, image_dir=tmp_path, workers=1)  # cache hit
    assert path.stat().st_mtime_ns == mtime
    pd.testing.assert_frame_equal(d1, d2)
    cfg.write_text(json.dumps({"config_hash": "stale"}))  # stale config -> re-extract
    cf.load_or_extract(["a1", "b2"], path, cfg, image_dir=tmp_path, workers=1)
    assert json.loads(cfg.read_text())["config_hash"] == cf.CONFIG_HASH


def test_feature_groups_exclude_forbidden_and_unmasked():
    cols = cf.chip_features(synth_chip()).keys()
    g = cf.feature_groups(cols)
    assert all("_all_" not in c for c in g["dist"])
    assert set(g["combined"]) == set(g["dist"]) | set(g["bright"]) | set(g["spatial"])
    assert not {"site_key", "sample_id", "t_firms"} & set(g["combined"])
    assert "px_clear_frac" not in g["combined"]


@pytest.mark.skipif(not cf.CACHE_PATH.exists() or not (DATA_DIR / "train.csv").exists(),
                    reason="cache/data not present")
def test_real_cache_covers_all_ids_and_matches_fresh_extraction():
    train, test, *_ = load_tables()
    df = pd.read_parquet(cf.CACHE_PATH)
    assert set(df[ID_COL]) == set(train[ID_COL]) | set(test[ID_COL])
    assert not df[ID_COL].duplicated().any()
    sid = sorted(df[ID_COL])[7]
    fresh = cf.chip_features(cf.read_chip(sid))
    row = df.set_index(ID_COL).loc[sid]
    for k, v in fresh.items():
        assert (np.isnan(v) and np.isnan(row[k])) or row[k] == v, k
