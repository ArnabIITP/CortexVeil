"""Core workspace configuration and sandbox-safe MNE setup."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MNE_HOME_DIR = ROOT_DIR / ".mne_home"
MNE_DATA_DIR = ROOT_DIR / "data" / "mne_data"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DEMO_SUBSET_PATH = ROOT_DIR / "data" / "demo" / "demo_eegmmidb_subset.npz"
OUTPUTS_DIR = ROOT_DIR / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
REPORTS_DIR = OUTPUTS_DIR / "reports"

ALL_SUBJECTS = list(range(1, 110))  # 109 subjects: S001 .. S109
ALL_RUNS = list(range(1, 15))       # 14 runs per subject
BASELINE_RUNS = [1, 2]              # 1: eyes open, 2: eyes closed
MI_LR_RUNS = [4, 8, 12]             # Motor imagery: left vs right fist
MI_FF_RUNS = [6, 10, 14]            # Motor imagery: both fists vs both feet
MI_ALL_RUNS = [4, 6, 8, 10, 12, 14] # All 6 motor imagery runs
ME_ALL_RUNS = [3, 5, 7, 9, 11, 13]  # All 6 motor execution runs

TARGET_SFREQ = 160.0
EXPECTED_N_CHANNELS = 64


def configure_mne_env() -> None:
    """Keep MNE config and data inside workspace so sandboxed runs never touch user home."""
    MNE_HOME_DIR.mkdir(parents=True, exist_ok=True)
    MNE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("_MNE_FAKE_HOME_DIR", str(MNE_HOME_DIR))
    os.environ.setdefault("MNE_DATASETS_EEGBCI_PATH", str(MNE_DATA_DIR))
    os.environ.setdefault("MNE_LOGGING_LEVEL", "WARNING")


def ensure_dirs() -> None:
    """Create standard workspace directories."""
    for d in (MNE_HOME_DIR, MNE_DATA_DIR, PROCESSED_DIR, CHECKPOINTS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
