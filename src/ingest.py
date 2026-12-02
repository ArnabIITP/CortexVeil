"""Download and audit all 109 subjects from PhysioNet EEGMMIDB via mne.datasets.eegbci."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.config import (
    ALL_RUNS,
    ALL_SUBJECTS,
    MNE_DATA_DIR,
    PROCESSED_DIR,
    configure_mne_env,
    ensure_dirs,
)

configure_mne_env()

import mne
from mne.datasets import eegbci


def fetch_subject_runs(
    subject: int,
    runs: list[int],
    data_dir: Path = MNE_DATA_DIR,
    max_retries: int = 3,
) -> tuple[int, list[Path]]:
    """Fetch all requested EEGBCI runs for a single subject with retries."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            paths = eegbci.load_data(
                subjects=subject,
                runs=runs,
                path=str(data_dir),
                update_path=False,
                verbose="ERROR",
            )
            return subject, [Path(p) for p in paths]
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(min(2.0 * attempt, 6.0))
    raise RuntimeError(f"Failed to download S{subject:03d} after {max_retries} attempts") from last_exc


def audit_edf_file(subject: int, run: int, path: Path) -> dict[str, Any]:
    """Read EDF header and annotations without preloading full signal."""
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    eegbci.standardize(raw)
    ann_counts = dict(Counter(raw.annotations.description))
    return {
        "subject": subject,
        "run": run,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sfreq": float(raw.info["sfreq"]),
        "n_channels": len(raw.ch_names),
        "n_times": int(raw.n_times),
        "duration_s": round(float(raw.n_times / raw.info["sfreq"]), 3),
        "ch_names": list(raw.ch_names),
        "annotations": ann_counts,
    }


def download_all(
    subjects: list[int] = ALL_SUBJECTS,
    runs: list[int] = ALL_RUNS,
    workers: int = 8,
    data_dir: Path = MNE_DATA_DIR,
) -> dict[int, list[Path]]:
    """Download EEGBCI runs across subjects concurrently using mne.datasets.eegbci."""
    t0 = time.time()
    results: dict[int, list[Path]] = {}
    errors: list[tuple[int, str]] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_subject_runs, subj, runs, data_dir): subj
            for subj in subjects
        }
        completed = 0
        for fut in as_completed(futures):
            subj = futures[fut]
            try:
                s_id, paths = fut.result()
                results[s_id] = paths
            except Exception as exc:  # noqa: BLE001
                errors.append((subj, str(exc)))
            completed += 1
            if completed % 10 == 0 or completed == len(subjects):
                elapsed = time.time() - t0
                print(
                    f"[ingest] Downloaded {completed}/{len(subjects)} subjects "
                    f"({len(errors)} errors) in {elapsed:.1f}s",
                    flush=True,
                )

    if errors:
        raise RuntimeError(f"Ingestion failed for {len(errors)} subjects: {errors[:5]}")
    return results


def build_manifest(
    subject_paths: dict[int, list[Path]],
    runs: list[int],
    out_path: Path = PROCESSED_DIR / "ingest_manifest.json",
) -> dict[str, Any]:
    """Audit all downloaded EDF files and save structured metadata manifest."""
    records: list[dict[str, Any]] = []
    sfreq_counts: Counter[float] = Counter()
    ch_count_dist: Counter[int] = Counter()
    ref_channels: list[str] | None = None
    channel_mismatch_subjects: list[int] = []
    total_bytes = 0

    for subj in sorted(subject_paths):
        for run, path in zip(runs, subject_paths[subj], strict=True):
            rec = audit_edf_file(subj, run, path)
            records.append(rec)
            sfreq_counts[rec["sfreq"]] += 1
            ch_count_dist[rec["n_channels"]] += 1
            total_bytes += rec["size_bytes"]
            if ref_channels is None:
                ref_channels = rec["ch_names"]
            elif rec["ch_names"] != ref_channels and subj not in channel_mismatch_subjects:
                channel_mismatch_subjects.append(subj)

    manifest = {
        "n_subjects": len(subject_paths),
        "n_runs_per_subject": len(runs),
        "n_files": len(records),
        "total_gb": round(total_bytes / 1e9, 4),
        "sfreq_distribution": {str(k): v for k, v in sfreq_counts.items()},
        "n_channels_distribution": {str(k): v for k, v in ch_count_dist.items()},
        "reference_channels": ref_channels or [],
        "channel_mismatch_subjects": channel_mismatch_subjects,
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PhysioNet EEGMMIDB via mne.datasets.eegbci")
    parser.add_argument("--start-subject", type=int, default=1)
    parser.add_argument("--end-subject", type=int, default=109)
    parser.add_argument("--runs", type=int, nargs="+", default=ALL_RUNS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    subjects = list(range(args.start_subject, args.end_subject + 1))

    if args.audit_only:
        subject_paths = {
            s: [
                MNE_DATA_DIR
                / "MNE-eegbci-data"
                / "files"
                / "eegmmidb"
                / "1.0.0"
                / f"S{s:03d}"
                / f"S{s:03d}R{r:02d}.edf"
                for r in args.runs
            ]
            for s in subjects
        }
    else:
        subject_paths = download_all(subjects=subjects, runs=args.runs, workers=args.workers)

    manifest = build_manifest(subject_paths, args.runs)
    print(
        f"[ingest] Manifest saved: {manifest['n_subjects']} subjects, "
        f"{manifest['n_files']} files, {manifest['total_gb']} GB | "
        f"sfreq={manifest['sfreq_distribution']} | "
        f"n_ch={manifest['n_channels_distribution']} | "
        f"ch_mismatches={manifest['channel_mismatch_subjects']}"
    )


if __name__ == "__main__":
    main()
