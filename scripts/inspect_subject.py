"""Inspect downloaded EEGBCI EDF metadata and signal statistics."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MNE_DATA_DIR, configure_mne_env

configure_mne_env()

import mne
import numpy as np
from mne.datasets import eegbci


def main() -> None:
    paths = eegbci.load_data(
        subjects=1,
        runs=list(range(1, 15)),
        path=str(MNE_DATA_DIR),
        update_path=False,
    )
    for idx, p in enumerate(paths, start=1):
        raw = mne.io.read_raw_edf(p, preload=True, verbose=False)
        eegbci.standardize(raw)
        data = raw.get_data()
        ann_counts = dict(Counter(raw.annotations.description))
        ann_durs = sorted({round(float(d), 3) for d in raw.annotations.duration})
        print(
            f"R{idx:02d} | sfreq={raw.info['sfreq']} | n_ch={len(raw.ch_names)} | "
            f"n_samp={raw.n_times} | dur={raw.times[-1]:.2f}s | "
            f"mean_uv={np.mean(data)*1e6:.2f} | std_uv={np.std(data)*1e6:.2f} | "
            f"ann={ann_counts} | durs={ann_durs[:5]}"
        )
    print("Standardized channels (64):", raw.ch_names)


if __name__ == "__main__":
    main()
