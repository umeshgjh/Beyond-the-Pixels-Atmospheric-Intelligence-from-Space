"""Paths, constants and CSV loading for the OBSCURA dataset (schema verified in reports/dataset_inspection.md)."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "obscura"  # official download, read-only
IMAGE_DIR = DATA_DIR / "images"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

ID_COL = "sample_id"
GROUP_COL = "site_key"
TARGETS = ["t_ch4", "t_no2", "t_co", "t_aai", "t_firms"]
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12", "SCL", "CLDPRB"]
REFLECTANCE_BANDS = BANDS[:12]
SCL_CLASSES = {
    0: "no_data", 1: "saturated", 2: "dark/topo_shadow", 3: "cloud_shadow", 4: "vegetation",
    5: "bare", 6: "water", 7: "unclassified", 8: "cloud_med", 9: "cloud_high", 10: "cirrus", 11: "snow",
}


def load_tables(data_dir: Path = DATA_DIR):
    """Return (train, test, sample_submission) DataFrames and the ordered feature list."""
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sub = pd.read_csv(data_dir / "sample_submission.csv")
    features = [c for c in test.columns if c != ID_COL]
    assert features == [c for c in train.columns if c not in (ID_COL, GROUP_COL, *TARGETS)]
    return train, test, sub, features
