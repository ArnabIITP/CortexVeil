"""On-device ONNX sanitization runtime with .ncc Ed25519 consent, scope, and revocation enforcement."""

from __future__ import annotations

import hmac
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.dataset import normalize_windows
from src.export_onnx import make_cpu_session
from src.ncc.crypto import (
    NCCSanitizerIntegrityError,
    NCCScopeError,
    sha256_file,
    sha256_prefixed,
    verify_ncc_signature,
)
from src.ncc.revocation import RevocationRegistry
from src.ncc.schema import validate_ncc_schema, verify_temporal_validity


def task_matches_scope(requested_task: str, permitted_tasks: list[str]) -> bool:
    """Return True if ``requested_task`` matches an entry or ``<ns>:*`` wildcard in ``permitted_tasks``."""
    if requested_task in permitted_tasks:
        return True
    if ":" in requested_task:
        ns = requested_task.split(":", 1)[0]
        if f"{ns}:*" in permitted_tasks:
            return True
    return "*" in permitted_tasks


def check_scope_policy(
    doc: dict[str, Any],
    requested_task: str,
    request_raw_eeg: bool = False,
    sfreq: float | None = None,
) -> None:
    """Enforce task allow-list, prohibited-uses block-list, raw EEG block, and sfreq bounds."""
    scope = doc["scope"]
    if request_raw_eeg and not scope.get("allow_raw_eeg", False):
        raise NCCScopeError(
            f"Consent {doc['consent_id']} forbids raw unsanitized EEG access (allow_raw_eeg=false)."
        )

    prohibited = set(scope.get("prohibited_uses", []))
    req_ns = requested_task.split(":", 1)[0] if ":" in requested_task else requested_task
    if requested_task in prohibited or req_ns in prohibited:
        raise NCCScopeError(
            f"Requested task {requested_task!r} is explicitly prohibited by consent {doc['consent_id']}."
        )

    if not task_matches_scope(requested_task, scope["permitted_tasks"]):
        raise NCCScopeError(
            f"Requested task {requested_task!r} is outside permitted_tasks={scope['permitted_tasks']}."
        )

    max_sfreq = scope.get("max_sampling_rate_hz")
    if sfreq is not None and max_sfreq is not None and float(sfreq) > float(max_sfreq):
        raise NCCScopeError(
            f"Requested sampling rate {sfreq} Hz exceeds permitted max_sampling_rate_hz={max_sfreq} Hz."
        )


def verify_consent_manifest(
    doc: dict[str, Any],
    requested_task: str,
    revocation_registry: RevocationRegistry | None = None,
    onnx_path: Path | None = None,
    trusted_key_id: str | None = None,
    request_raw_eeg: bool = False,
    sfreq: float | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run all normative .ncc verification checks (schema, Ed25519, expiry, CRL, scope, ONNX hash)."""
    validate_ncc_schema(doc)
    key_id = verify_ncc_signature(doc, trusted_key_id=trusted_key_id)
    verify_temporal_validity(doc, now=now)

    if revocation_registry is not None:
        revocation_registry.verify_not_revoked(doc)

    check_scope_policy(
        doc,
        requested_task=requested_task,
        request_raw_eeg=request_raw_eeg,
        sfreq=sfreq,
    )

    san = doc["sanitization"]
    actual_onnx_sha = None
    if san.get("required", True) and onnx_path is not None:
        if not onnx_path.is_file():
            raise NCCSanitizerIntegrityError(f"Missing ONNX sanitizer artifact: {onnx_path}")
        actual_onnx_sha = sha256_file(onnx_path)
        expected_sha = san["sanitizer_onnx_sha256"]
        if not hmac.compare_digest(actual_onnx_sha, expected_sha):
            raise NCCSanitizerIntegrityError(
                f"ONNX sanitizer hash mismatch: expected {expected_sha}, got {actual_onnx_sha}."
            )

    return {
        "valid": True,
        "consent_id": doc["consent_id"],
        "key_id": key_id,
        "requested_task": requested_task,
        "onnx_sha256": actual_onnx_sha,
    }


class ConsentedSanitizerRuntime:
    """Pure-software local EEG sanitization runtime gated by an Ed25519 .ncc manifest."""

    def __init__(
        self,
        consent_doc: dict[str, Any],
        onnx_path: Path,
        revocation_registry: RevocationRegistry | None = None,
        trusted_key_id: str | None = None,
        intra_threads: int = 4,
    ) -> None:
        self.consent_doc = consent_doc
        self.onnx_path = Path(onnx_path)
        self.revocation_registry = revocation_registry
        self.trusted_key_id = trusted_key_id

        # Verify cryptographic manifest and ONNX binary hash before creating inference session
        validate_ncc_schema(consent_doc)
        verify_ncc_signature(consent_doc, trusted_key_id=trusted_key_id)
        if revocation_registry is not None:
            revocation_registry.verify_not_revoked(consent_doc)

        actual_sha = sha256_file(self.onnx_path)
        expected_sha = consent_doc["sanitization"]["sanitizer_onnx_sha256"]
        if not hmac.compare_digest(actual_sha, expected_sha):
            raise NCCSanitizerIntegrityError(
                f"Refusing to load untrusted ONNX model: expected {expected_sha}, got {actual_sha}."
            )
        self.onnx_sha256 = actual_sha
        self.session = make_cpu_session(self.onnx_path, intra_threads=intra_threads)

    def sanitize_window(
        self,
        eeg_window: np.ndarray,
        requested_task: str,
        already_normalized: bool = False,
        sfreq: float = 160.0,
        now: datetime | None = None,
        request_raw_eeg: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Enforce .ncc consent at chunk time and execute <20ms local ONNX sanitization."""
        verify_consent_manifest(
            self.consent_doc,
            requested_task=requested_task,
            revocation_registry=self.revocation_registry,
            onnx_path=None,  # already verified at load; re-verifying sig/expiry/CRL per window
            trusted_key_id=self.trusted_key_id,
            request_raw_eeg=request_raw_eeg,
            sfreq=sfreq,
            now=now or datetime.now(timezone.utc),
        )

        x = np.asarray(eeg_window, dtype=np.float32)
        if x.ndim == 2:
            x = x[np.newaxis, :, :]
        if x.shape[1:] != (64, 640):
            raise ValueError(f"Expected window shape (B, 64, 640) or (64, 640), got {x.shape}")

        if not already_normalized:
            x = normalize_windows(x, norm="channel_zscore")

        t0 = time.perf_counter()
        sanitized = self.session.run(["eeg_sanitized"], {"eeg_raw": x})[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        receipt = {
            "consent_id": self.consent_doc["consent_id"],
            "requested_task": requested_task,
            "onnx_sha256": self.onnx_sha256,
            "output_sha256": sha256_prefixed(sanitized.tobytes(order="C")),
            "latency_ms": round(latency_ms, 4),
        }
        return sanitized, receipt
