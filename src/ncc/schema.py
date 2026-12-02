"""JSON Schema validation and .ncc Neural Consent Container builder/loader."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import jsonschema
from cryptography.hazmat.primitives.asymmetric import ed25519

from src.config import ROOT_DIR
from src.ncc.crypto import (
    NCC_VERSION,
    NCCExpiryError,
    NCCSchemaError,
    format_utc_timestamp,
    generate_revocation_secret,
    key_id_from_public_key,
    parse_utc_timestamp,
    sign_ncc_payload,
    verify_ncc_signature,
)

SCHEMA_PATH = ROOT_DIR / "spec" / "ncc-v1.0.0.schema.json"
_VALIDATOR: jsonschema.Draft202012Validator | None = None


def _get_validator() -> jsonschema.Draft202012Validator:
    global _VALIDATOR
    if _VALIDATOR is None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        _VALIDATOR = jsonschema.Draft202012Validator(
            schema, format_checker=jsonschema.FormatChecker()
        )
    return _VALIDATOR


def validate_ncc_schema(doc: dict[str, Any]) -> None:
    """Validate an .ncc manifest against JSON Schema v1.0.0 and temporal/range invariants."""
    validator = _get_validator()
    errors = sorted(validator.iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.path) or "<root>"
        raise NCCSchemaError(f"Schema violation at {loc}: {first.message}")

    issued_dt = parse_utc_timestamp(doc["issued_at"])
    expires_dt = parse_utc_timestamp(doc["expires_at"])
    not_before_dt = (
        parse_utc_timestamp(doc["not_before"]) if "not_before" in doc else issued_dt
    )
    if issued_dt >= expires_dt:
        raise NCCSchemaError("expires_at must be strictly later than issued_at.")
    if not_before_dt >= expires_dt:
        raise NCCSchemaError("expires_at must be strictly later than not_before.")

    bands = doc["scope"].get("permitted_frequency_bands_hz", [])
    for pair in bands:
        if pair[0] >= pair[1]:
            raise NCCSchemaError(f"Invalid frequency band {pair}: low must be < high.")


def verify_temporal_validity(
    doc: dict[str, Any],
    now: datetime | None = None,
) -> None:
    """Verify current UTC time lies inside ``[not_before, expires_at)``."""
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    issued_dt = parse_utc_timestamp(doc["issued_at"])
    not_before_dt = (
        parse_utc_timestamp(doc["not_before"]) if "not_before" in doc else issued_dt
    )
    expires_dt = parse_utc_timestamp(doc["expires_at"])

    if now_utc < not_before_dt:
        raise NCCExpiryError(
            f"Consent {doc['consent_id']} is not active until {doc.get('not_before', doc['issued_at'])}."
        )
    if now_utc >= expires_dt:
        raise NCCExpiryError(
            f"Consent {doc['consent_id']} expired at {doc['expires_at']}."
        )


def issue_ncc_consent(
    private_key: ed25519.Ed25519PrivateKey,
    bids_subject_id: str,
    app_id: str,
    purpose: str,
    permitted_tasks: list[str],
    sanitizer_model_id: str,
    sanitizer_onnx_sha256: str,
    sanitizer_runtime: str,
    bids_entity_labels: dict[str, str],
    recording_file: str,
    recording_sha256: str,
    ttl_seconds: int = 86400,
    not_before_offset_seconds: int = 0,
    prohibited_uses: list[str] | None = None,
    allow_raw_eeg: bool = False,
    allow_storage: bool = True,
    max_sampling_rate_hz: float = 160.0,
    permitted_frequency_bands_hz: list[list[float]] | None = None,
    permitted_channels: str | list[str] = "*",
    sidecar_json: str | None = None,
    sidecar_json_sha256: str | None = None,
    stream_mode: bool = False,
    max_latency_budget_ms: float = 20.0,
    privacy_attestation: dict[str, Any] | None = None,
    crl_uri: str | None = None,
    issued_at: datetime | None = None,
    consent_id: str | None = None,
    revocation_pair: tuple[str, str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Build and Ed25519-sign a schema-valid .ncc manifest.

    Returns ``(signed_ncc_dict, revocation_secret_hex)``. Keep ``revocation_secret_hex``
    in the subject's private wallet for instant preimage revocation.
    """
    now_dt = (issued_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    nb_dt = now_dt + timedelta(seconds=not_before_offset_seconds)
    exp_dt = now_dt + timedelta(seconds=ttl_seconds)

    key_id = key_id_from_public_key(private_key.public_key())
    if revocation_pair is not None:
        revocation_secret_hex, revocation_hash = revocation_pair
    else:
        revocation_secret_hex, revocation_hash = generate_revocation_secret()

    if prohibited_uses is None:
        prohibited_uses = [
            "biometric_reidentification",
            "emotion_inference",
            "cognitive_profiling",
            "cross_session_tracking",
        ]
    if permitted_frequency_bands_hz is None:
        permitted_frequency_bands_hz = [[1.5, 31.0]]

    sanitization_block: dict[str, Any] = {
        "required": True,
        "sanitizer_model_id": sanitizer_model_id,
        "sanitizer_onnx_sha256": sanitizer_onnx_sha256,
        "sanitizer_runtime": sanitizer_runtime,
        "max_latency_budget_ms": max_latency_budget_ms,
    }
    if privacy_attestation is not None:
        sanitization_block["privacy_attestation"] = privacy_attestation

    bids_block: dict[str, Any] = {
        "bids_version": "1.9.0",
        "entity_labels": bids_entity_labels,
        "recording_file": recording_file,
        "recording_sha256": recording_sha256,
        "stream_mode": stream_mode,
    }
    if sidecar_json is not None:
        bids_block["sidecar_json"] = sidecar_json
    if sidecar_json_sha256 is not None:
        bids_block["sidecar_json_sha256"] = sidecar_json_sha256

    revocation_block: dict[str, Any] = {
        "revocation_hash": revocation_hash,
        "hash_algorithm": "SHA-256",
    }
    if crl_uri is not None:
        revocation_block["crl_uri"] = crl_uri

    unsigned_payload: dict[str, Any] = {
        "ncc_version": NCC_VERSION,
        "consent_id": consent_id or f"ncc-{uuid.uuid4().hex}",
        "issued_at": format_utc_timestamp(now_dt),
        "not_before": format_utc_timestamp(nb_dt),
        "expires_at": format_utc_timestamp(exp_dt),
        "subject": {
            "bids_subject_id": bids_subject_id,
            "subject_key_id": key_id,
        },
        "grantee": {
            "app_id": app_id,
            "purpose": purpose,
        },
        "scope": {
            "permitted_tasks": permitted_tasks,
            "prohibited_uses": prohibited_uses,
            "allow_raw_eeg": allow_raw_eeg,
            "allow_storage": allow_storage,
            "max_sampling_rate_hz": max_sampling_rate_hz,
            "permitted_frequency_bands_hz": permitted_frequency_bands_hz,
            "permitted_channels": permitted_channels,
        },
        "sanitization": sanitization_block,
        "bids_binding": bids_block,
        "revocation": revocation_block,
    }

    signed_doc = sign_ncc_payload(unsigned_payload, private_key)
    validate_ncc_schema(signed_doc)
    verify_ncc_signature(signed_doc, trusted_key_id=key_id)
    return signed_doc, revocation_secret_hex


def save_ncc(doc: dict[str, Any], path: Path) -> Path:
    """Validate and write signed .ncc sidecar manifest to disk."""
    validate_ncc_schema(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_ncc(path: Path) -> dict[str, Any]:
    """Load an .ncc sidecar JSON file and validate its schema."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    validate_ncc_schema(doc)
    return doc
