"""BIDS-EEG sidecar binder, sanitized EDF writer, and .ncc integrity verifier."""

from __future__ import annotations

import hmac
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyedflib
from cryptography.hazmat.primitives.asymmetric import ed25519

from src.ncc.crypto import (
    NCCSanitizerIntegrityError,
    generate_revocation_secret,
    sha256_file,
)
from src.ncc.revocation import RevocationRegistry
from src.ncc.runtime import verify_consent_manifest
from src.ncc.schema import issue_ncc_consent, load_ncc, save_ncc
from src.preprocess import CANONICAL_CHANNELS


def write_edf_recording(
    eeg_data: np.ndarray,
    edf_path: Path,
    ch_names: list[str] = CANONICAL_CHANNELS,
    sfreq: int = 160,
    subject_code: str = "sub-001",
) -> Path:
    """Write ``(n_channels, n_samples)`` float EEG array to a standard EDF file via pyEDFlib."""
    edf_path.parent.mkdir(parents=True, exist_ok=True)
    n_ch, n_samp = eeg_data.shape
    if n_ch != len(ch_names):
        raise ValueError(f"Channel count mismatch: data={n_ch}, ch_names={len(ch_names)}")

    max_abs = float(np.max(np.abs(eeg_data))) if n_samp > 0 else 1.0
    phys_bound = max(round(max_abs * 1.1, 2), 10.0)

    writer = pyedflib.EdfWriter(str(edf_path), n_ch, file_type=pyedflib.FILETYPE_EDFPLUS)
    try:
        writer.setPatientCode(subject_code)
        headers = []
        for ch in ch_names:
            headers.append(
                {
                    "label": ch[:16],
                    "dimension": "uV",
                    "sample_frequency": int(sfreq),
                    "physical_min": -phys_bound,
                    "physical_max": phys_bound,
                    "digital_min": -32768,
                    "digital_max": 32767,
                    "transducer": "Active EEG electrode (sanitized)",
                    "prefilter": "FIR 1.5-31Hz + SpatialProj + AdvFilter",
                }
            )
        writer.setSignalHeaders(headers)
        writer.writeSamples(np.ascontiguousarray(eeg_data, dtype=np.float64))
    finally:
        writer.close()
    return edf_path


def export_bids_sanitized_recording(
    bids_root: Path,
    subject_label: str,
    task_label: str,
    run_label: str,
    sanitized_windows: np.ndarray,
    event_labels: list[str],
    private_key: ed25519.Ed25519PrivateKey,
    onnx_path: Path,
    permitted_tasks: list[str],
    app_id: str = "aac-motor-decoder",
    purpose: str = "Sanitized motor imagery BCI command decoding",
    sanitizer_model_id: str = "signal-sanitizer-v1",
    sanitizer_runtime: str = "onnxruntime-int8",
    ttl_seconds: int = 86400,
    privacy_attestation: dict[str, Any] | None = None,
    crl_uri: str | None = None,
    sfreq: float = 160.0,
) -> dict[str, Any]:
    """Write a complete BIDS-EEG directory with sanitized EDF, JSON/TSV sidecars, and signed .ncc."""
    bids_root.mkdir(parents=True, exist_ok=True)

    # BIDS dataset_description.json & .bidsignore
    desc_path = bids_root / "dataset_description.json"
    if not desc_path.exists():
        desc_path.write_text(
            json.dumps(
                {
                    "Name": "PhysioNet EEGMMIDB Sanitized BIDS Derivative",
                    "BIDSVersion": "1.9.0",
                    "DatasetType": "derivative",
                    "GeneratedBy": [
                        {
                            "Name": sanitizer_model_id,
                            "Version": "1.0.0",
                            "Description": "On-device adversarial/spectral EEG sanitization with .ncc consent",
                        }
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    bidsignore = bids_root / ".bidsignore"
    if not bidsignore.exists():
        bidsignore.write_text("*_eeg.ncc\n", encoding="utf-8")

    eeg_dir = bids_root / f"sub-{subject_label}" / "eeg"
    eeg_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sub-{subject_label}_task-{task_label}_run-{run_label}_desc-sanitized"

    # Concatenate (N_win, 64, 640) -> (64, N_win * 640) and scale standardized signal to uV-like range
    if sanitized_windows.ndim == 2:
        sanitized_windows = sanitized_windows[np.newaxis, :, :]
    n_win, n_ch, win_samples = sanitized_windows.shape
    continuous = np.transpose(sanitized_windows, (1, 0, 2)).reshape(n_ch, n_win * win_samples)

    edf_file = eeg_dir / f"{stem}_eeg.edf"
    write_edf_recording(
        continuous,
        edf_file,
        ch_names=CANONICAL_CHANNELS,
        sfreq=int(sfreq),
        subject_code=f"sub-{subject_label}",
    )
    recording_sha256 = sha256_file(edf_file)

    # Write channels.tsv & events.tsv
    channels_tsv = eeg_dir / f"{stem}_channels.tsv"
    ch_lines = ["name\ttype\tunits\tsampling_frequency\tstatus"]
    for ch in CANONICAL_CHANNELS:
        ch_lines.append(f"{ch}\tEEG\tuV\t{int(sfreq)}\tgood")
    channels_tsv.write_text("\n".join(ch_lines) + "\n", encoding="utf-8")

    events_tsv = eeg_dir / f"{stem}_events.tsv"
    ev_lines = ["onset\tduration\ttrial_type"]
    win_sec = win_samples / float(sfreq)
    for idx, lbl in enumerate(event_labels):
        ev_lines.append(f"{idx * win_sec:.3f}\t{win_sec:.3f}\t{lbl}")
    events_tsv.write_text("\n".join(ev_lines) + "\n", encoding="utf-8")

    # Write _eeg.json and issue .ncc sidecar in a single consistent pass
    eeg_json_path = eeg_dir / f"{stem}_eeg.json"
    ncc_path = eeg_dir / f"{stem}_eeg.ncc"
    onnx_sha256 = sha256_file(onnx_path)
    consent_id = f"ncc-{uuid.uuid4().hex}"
    rev_secret_hex, rev_hash = generate_revocation_secret()

    eeg_json_payload = {
        "TaskName": task_label,
        "SamplingFrequency": float(sfreq),
        "PowerLineFrequency": 60,
        "EEGChannelCount": n_ch,
        "EEGReference": "CAR",
        "RecordingDuration": round(n_win * win_sec, 3),
        "RecordingType": "continuous",
        "SoftwareFilters": {
            "SignalSanitizer": {
                "ModelId": sanitizer_model_id,
                "Runtime": sanitizer_runtime,
                "OnnxSha256": onnx_sha256,
            }
        },
        "NeuralConsentContainer": {
            "Version": "1.0.0",
            "SidecarFile": ncc_path.name,
            "ConsentId": consent_id,
            "RevocationHash": rev_hash,
            "PermittedTasks": permitted_tasks,
            "Sanitized": True,
        },
    }
    eeg_json_path.write_text(json.dumps(eeg_json_payload, indent=2) + "\n", encoding="utf-8")
    sidecar_json_sha256 = sha256_file(eeg_json_path)

    final_doc, final_rev_secret_hex = issue_ncc_consent(
        private_key=private_key,
        bids_subject_id=f"sub-{subject_label}",
        app_id=app_id,
        purpose=purpose,
        permitted_tasks=permitted_tasks,
        sanitizer_model_id=sanitizer_model_id,
        sanitizer_onnx_sha256=onnx_sha256,
        sanitizer_runtime=sanitizer_runtime,
        bids_entity_labels={
            "sub": subject_label,
            "task": task_label,
            "run": run_label,
            "desc": "sanitized",
        },
        recording_file=edf_file.name,
        recording_sha256=recording_sha256,
        sidecar_json=eeg_json_path.name,
        sidecar_json_sha256=sidecar_json_sha256,
        ttl_seconds=ttl_seconds,
        privacy_attestation=privacy_attestation,
        crl_uri=crl_uri,
        consent_id=consent_id,
        revocation_pair=(rev_secret_hex, rev_hash),
    )
    save_ncc(final_doc, ncc_path)

    return {
        "bids_root": str(bids_root),
        "edf_file": str(edf_file),
        "eeg_json": str(eeg_json_path),
        "channels_tsv": str(channels_tsv),
        "events_tsv": str(events_tsv),
        "ncc_file": str(ncc_path),
        "consent_id": final_doc["consent_id"],
        "revocation_hash": final_doc["revocation"]["revocation_hash"],
        "revocation_secret_hex": final_rev_secret_hex,
        "recording_sha256": recording_sha256,
        "sidecar_json_sha256": sidecar_json_sha256,
    }


def verify_bids_recording(
    ncc_path: Path,
    requested_task: str,
    revocation_registry: RevocationRegistry | None = None,
    onnx_path: Path | None = None,
    trusted_key_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Verify an .ncc sidecar together with its bound BIDS EDF recording and _eeg.json files."""
    doc = load_ncc(ncc_path)
    result = verify_consent_manifest(
        doc,
        requested_task=requested_task,
        revocation_registry=revocation_registry,
        onnx_path=onnx_path,
        trusted_key_id=trusted_key_id,
        now=now,
    )

    bids = doc["bids_binding"]
    if not bids.get("stream_mode", False):
        rec_path = ncc_path.parent / bids["recording_file"]
        if not rec_path.is_file():
            raise NCCSanitizerIntegrityError(f"Missing bound BIDS recording: {rec_path}")
        actual_rec_sha = sha256_file(rec_path)
        if not hmac.compare_digest(actual_rec_sha, bids["recording_sha256"]):
            raise NCCSanitizerIntegrityError(
                f"BIDS recording SHA-256 mismatch: expected {bids['recording_sha256']}, got {actual_rec_sha}."
            )
        result["recording_sha256"] = actual_rec_sha

        if "sidecar_json" in bids and "sidecar_json_sha256" in bids:
            json_path = ncc_path.parent / bids["sidecar_json"]
            if not json_path.is_file():
                raise NCCSanitizerIntegrityError(f"Missing bound BIDS JSON sidecar: {json_path}")
            actual_json_sha = sha256_file(json_path)
            if not hmac.compare_digest(actual_json_sha, bids["sidecar_json_sha256"]):
                raise NCCSanitizerIntegrityError(
                    f"BIDS JSON sidecar SHA-256 mismatch: expected {bids['sidecar_json_sha256']}, got {actual_json_sha}."
                )
            result["sidecar_json_sha256"] = actual_json_sha

    return result
