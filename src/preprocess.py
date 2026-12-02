"""Preprocess 109-subject PhysioNet EEGMMIDB into a memory-mapped benchmark cache."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from src.config import (
    ALL_RUNS,
    ALL_SUBJECTS,
    BASELINE_RUNS,
    EXPECTED_N_CHANNELS,
    ME_ALL_RUNS,
    MI_ALL_RUNS,
    MI_FF_RUNS,
    MI_LR_RUNS,
    MNE_DATA_DIR,
    PROCESSED_DIR,
    TARGET_SFREQ,
    configure_mne_env,
    ensure_dirs,
)

configure_mne_env()

import mne
import numpy as np
from mne.datasets import eegbci

CANONICAL_CHANNELS = [
    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "Fp1", "Fpz", "Fp2",
    "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FT8", "T7", "T8", "T9", "T10", "TP7", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz",
]

EVENT_MAP = {"T0": 0, "T1": 1, "T2": 2}


def get_run_type(run: int) -> int:
    """Map run number (1..14) to categorical run_type ID."""
    if run == 1:
        return 0  # baseline eyes open
    if run == 2:
        return 1  # baseline eyes closed
    if run in (3, 7, 11):
        return 2  # motor execution L/R
    if run in MI_LR_RUNS:
        return 3  # motor imagery L/R
    if run in (5, 9, 13):
        return 4  # motor execution fists/feet
    if run in MI_FF_RUNS:
        return 5  # motor imagery fists/feet
    raise ValueError(f"Unexpected EEGBCI run number: {run}")


def map_task_label(run: int, event_code: int) -> int:
    """Map (run, event_code) to unified 5-class motor label:
    0=left_fist, 1=right_fist, 2=both_fists, 3=both_feet, 4=rest, -1=baseline_only.
    """
    if run in BASELINE_RUNS:
        return -1
    if event_code == 0:
        return 4  # rest T0 in task run
    if run in (3, 4, 7, 8, 11, 12):
        return 0 if event_code == 1 else 1
    if run in (5, 6, 9, 10, 13, 14):
        return 2 if event_code == 1 else 3
    return -1


def edf_path(subject: int, run: int, data_dir: Path = MNE_DATA_DIR) -> Path:
    """Return expected local EDF file path for (subject, run)."""
    return (
        data_dir
        / "MNE-eegbci-data"
        / "files"
        / "eegmmidb"
        / "1.0.0"
        / f"S{subject:03d}"
        / f"S{subject:03d}R{run:02d}.edf"
    )


def extract_window_specs(
    raw: mne.io.BaseRaw,
    run: int,
    target_sfreq: float,
    window_samples: int,
    n_times: int,
    min_duration_sec: float = 3.9,
) -> tuple[list[tuple[int, int]], int]:
    """Compute valid (start_sample, event_code) pairs and skipped short/tail counts."""
    specs: list[tuple[int, int]] = []
    skipped = 0

    if run in BASELINE_RUNS:
        for start in range(0, n_times - window_samples + 1, window_samples):
            specs.append((start, 0))
        return specs, skipped

    for onset, dur, desc in zip(
        raw.annotations.onset, raw.annotations.duration, raw.annotations.description
    ):
        if desc not in EVENT_MAP:
            continue
        if float(dur) < min_duration_sec:
            skipped += 1
            continue
        start = int(round(float(onset) * target_sfreq))
        if start < 0:
            continue
        if start + window_samples <= n_times:
            specs.append((start, EVENT_MAP[desc]))
        else:
            skipped += 1
    return specs, skipped


def load_edf_windows(
    edf_file: Path,
    filename_hint: str | None = None,
    l_freq: float = 1.0,
    h_freq: float = 50.0,
    target_sfreq: float = TARGET_SFREQ,
    window_samples: int = 640,
) -> tuple[np.ndarray, np.ndarray, int, int | None]:
    """Load, standardize, bandpass, CAR, and slice an EDF file into ``(N, 64, 640)`` uV windows."""
    hint = filename_hint or edf_file.name
    raw = mne.io.read_raw_edf(edf_file, preload=True, verbose="ERROR")
    eegbci.standardize(raw)

    ch_lookup = {c.lower(): c for c in raw.ch_names}
    matched = [ch_lookup.get(c.lower()) for c in CANONICAL_CHANNELS]
    if any(m is None for m in matched):
        missing = [c for c, m in zip(CANONICAL_CHANNELS, matched) if m is None]
        raise ValueError(
            f"EDF is missing required 64-channel EEG labels (e.g. {missing[:5]})."
        )
    raw.pick([m for m in matched if m is not None])
    if raw.ch_names != CANONICAL_CHANNELS:
        raw.rename_channels(dict(zip(raw.ch_names, CANONICAL_CHANNELS)))

    if abs(float(raw.info["sfreq"]) - target_sfreq) > 1e-3:
        raw.resample(target_sfreq, npad="auto", verbose="ERROR")

    raw.filter(
        l_freq=l_freq,
        h_freq=h_freq,
        method="iir",
        iir_params={"order": 4, "ftype": "butter"},
        verbose="ERROR",
    )
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    data_uv = (raw.get_data() * 1e6).astype(np.float32)

    run_match = re.search(r"R(\d{2})|run-(\d+)", hint, flags=re.IGNORECASE)
    guessed_run = int(run_match.group(1) or run_match.group(2)) if run_match else 12

    specs, _ = extract_window_specs(
        raw, guessed_run, target_sfreq, window_samples, data_uv.shape[1], min_duration_sec=3.9
    )
    if not specs:
        specs = [
            (start, 0)
            for start in range(0, data_uv.shape[1] - window_samples + 1, window_samples)
        ]
    if not specs:
        raise ValueError(
            f"EDF recording is shorter than {window_samples / target_sfreq:.1f}s @ {target_sfreq} Hz."
        )

    wins = np.stack([data_uv[:, st : st + window_samples] for st, _ in specs], axis=0)
    t_lbl = np.array([map_task_label(guessed_run, ev) for _, ev in specs], dtype=np.int8)

    subj_match = re.search(r"S(\d{3})|sub-(\d{3})", hint, flags=re.IGNORECASE)
    subj_num: int | None = None
    if subj_match:
        num = int(subj_match.group(1) or subj_match.group(2))
        if 1 <= num <= 109:
            subj_num = num

    return wins, t_lbl, guessed_run, subj_num


def preprocess_and_cache(
    subjects: list[int] = ALL_SUBJECTS,
    runs: list[int] = ALL_RUNS,
    window_sec: float = 4.0,
    l_freq: float = 1.0,
    h_freq: float = 50.0,
    target_sfreq: float = TARGET_SFREQ,
    out_dir: Path = PROCESSED_DIR,
    data_dir: Path = MNE_DATA_DIR,
) -> dict[str, Any]:
    """Bandpass (1-50 Hz), CAR, resample to 160 Hz, and stream windows to float32 memmap."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    window_samples = int(round(window_sec * target_sfreq))

    file_entries: list[tuple[int, int, Path]] = []
    for subj in subjects:
        for run in runs:
            p = edf_path(subj, run, data_dir)
            if not p.is_file():
                raise FileNotFoundError(f"Missing EDF file: {p}")
            file_entries.append((subj, run, p))

    print(
        f"[preprocess] Processing {len(file_entries)} EDF files "
        f"({len(subjects)} subjects x {len(runs)} runs, "
        f"window={window_sec}s / {window_samples} samples @ {target_sfreq} Hz)...",
        flush=True,
    )

    memmap_path = out_dir / "signals.dat"
    subject_ids: list[int] = []
    run_ids: list[int] = []
    run_types: list[int] = []
    event_codes: list[int] = []
    task_labels: list[int] = []
    is_mi_list: list[bool] = []
    is_me_list: list[bool] = []
    win_indices: list[int] = []

    resampled_files = 0
    skipped_tail_total = 0
    nan_count = 0
    max_abs_uv = 0.0
    sum_sq = 0.0
    total_elems = 0
    total_windows = 0

    with open(memmap_path, "wb") as bin_file:
        for idx, (subj, run, path) in enumerate(file_entries, start=1):
            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
            eegbci.standardize(raw)
            raw.pick(CANONICAL_CHANNELS)
            if raw.ch_names != CANONICAL_CHANNELS:
                raw.reorder_channels(CANONICAL_CHANNELS)

            if abs(float(raw.info["sfreq"]) - target_sfreq) > 1e-3:
                raw.resample(target_sfreq, npad="auto", verbose="ERROR")
                resampled_files += 1

            raw.filter(
                l_freq=l_freq,
                h_freq=h_freq,
                method="iir",
                iir_params={"order": 4, "ftype": "butter"},
                verbose="ERROR",
            )
            raw.set_eeg_reference("average", projection=False, verbose="ERROR")

            data_uv = (raw.get_data() * 1e6).astype(np.float32, copy=False)
            specs, skipped_tail = extract_window_specs(
                raw,
                run,
                target_sfreq,
                window_samples,
                data_uv.shape[1],
                min_duration_sec=max(window_sec - 0.1, 0.5),
            )
            skipped_tail_total += skipped_tail

            if not specs:
                continue

            run_type = get_run_type(run)
            is_mi = run in MI_ALL_RUNS
            is_me = run in ME_ALL_RUNS

            batch = np.empty(
                (len(specs), EXPECTED_N_CHANNELS, window_samples), dtype=np.float32
            )
            for w_i, (start, ev_code) in enumerate(specs):
                win = data_uv[:, start : start + window_samples]
                if not np.isfinite(win).all():
                    nan_count += int(win.size - np.isfinite(win).sum())
                    win = np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0)
                batch[w_i] = win

                subject_ids.append(subj - 1)
                run_ids.append(run)
                run_types.append(run_type)
                event_codes.append(ev_code)
                task_labels.append(map_task_label(run, ev_code))
                is_mi_list.append(is_mi)
                is_me_list.append(is_me)
                win_indices.append(w_i)

            bin_file.write(batch.tobytes(order="C"))
            total_windows += len(specs)
            cur_max = float(np.max(np.abs(batch)))
            if cur_max > max_abs_uv:
                max_abs_uv = cur_max
            sum_sq += float(np.sum(batch.astype(np.float64) ** 2))
            total_elems += batch.size

            if idx % 140 == 0 or idx == len(file_entries):
                bin_file.flush()
                print(
                    f"[preprocess] Processed {idx}/{len(file_entries)} files "
                    f"({total_windows} windows) in {time.time() - t0:.1f}s",
                    flush=True,
                )

    meta_path = out_dir / "metadata.npz"
    np.savez(
        meta_path,
        subject_id=np.asarray(subject_ids, dtype=np.int16),
        run=np.asarray(run_ids, dtype=np.int16),
        run_type=np.asarray(run_types, dtype=np.int8),
        event_code=np.asarray(event_codes, dtype=np.int8),
        task_label=np.asarray(task_labels, dtype=np.int8),
        is_mi=np.asarray(is_mi_list, dtype=bool),
        is_me=np.asarray(is_me_list, dtype=bool),
        window_idx_in_run=np.asarray(win_indices, dtype=np.int16),
    )

    rms_uv = float(np.sqrt(sum_sq / max(total_elems, 1)))
    summary = {
        "n_subjects": len(subjects),
        "n_runs": len(runs),
        "n_windows": int(total_windows),
        "n_channels": EXPECTED_N_CHANNELS,
        "window_sec": window_sec,
        "window_samples": window_samples,
        "target_sfreq": target_sfreq,
        "bandpass_hz": [l_freq, h_freq],
        "reference": "CAR",
        "units": "uV",
        "channels": CANONICAL_CHANNELS,
        "resampled_edf_files": resampled_files,
        "skipped_tail_windows": skipped_tail_total,
        "nan_elements_fixed": nan_count,
        "rms_uv": round(rms_uv, 4),
        "max_abs_uv": round(max_abs_uv, 4),
        "memmap_path": str(memmap_path),
        "memmap_gb": round(memmap_path.stat().st_size / 1e9, 4),
        "metadata_path": str(meta_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary_path = out_dir / "preprocess_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess EEGBCI into memmap cache")
    parser.add_argument("--start-subject", type=int, default=1)
    parser.add_argument("--end-subject", type=int, default=109)
    parser.add_argument("--window-sec", type=float, default=4.0)
    parser.add_argument("--l-freq", type=float, default=1.0)
    parser.add_argument("--h-freq", type=float, default=50.0)
    args = parser.parse_args()

    ensure_dirs()
    subjects = list(range(args.start_subject, args.end_subject + 1))
    summary = preprocess_and_cache(
        subjects=subjects,
        runs=ALL_RUNS,
        window_sec=args.window_sec,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
    )
    print("[preprocess] Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
