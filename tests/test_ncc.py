"""Tests for open .ncc (Neural Consent Container) Ed25519 crypto, scopes, expiry, revocation, and BIDS."""

from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from src.config import OUTPUTS_DIR, configure_mne_env

configure_mne_env()

import mne

from src.models.sanitizer import SignalSanitizer
from src.export_onnx import export_fp32_onnx
from src.ncc import (
    ConsentedSanitizerRuntime,
    NCCExpiryError,
    NCCRevokedError,
    NCCSanitizerIntegrityError,
    NCCSchemaError,
    NCCScopeError,
    NCCSignatureError,
    RevocationRegistry,
    export_bids_sanitized_recording,
    generate_ed25519_keypair,
    issue_ncc_consent,
    load_ncc,
    load_private_key,
    save_keypair,
    save_ncc,
    sha256_file,
    sign_ncc_payload,
    validate_ncc_schema,
    verify_bids_recording,
    verify_consent_manifest,
    verify_ncc_signature,
)


def _make_dummy_onnx(tmp_path: Path) -> Path:
    model = SignalSanitizer(n_channels=64, bottleneck_dim=16).eval()
    return export_fp32_onnx(model, tmp_path / "sanitizer_test.onnx")


def _issue_sample(
    tmp_path: Path,
    onnx_path: Path,
    permitted_tasks: list[str] | None = None,
    ttl_seconds: int = 3600,
    not_before_offset_seconds: int = 0,
    issued_at: datetime | None = None,
):
    priv, pub, key_id = generate_ed25519_keypair()
    doc, secret_hex = issue_ncc_consent(
        private_key=priv,
        bids_subject_id="sub-001",
        app_id="aac-cursor-v1",
        purpose="2-class motor imagery AAC cursor",
        permitted_tasks=permitted_tasks or ["motor_imagery:left_right"],
        sanitizer_model_id="signal-sanitizer-v1",
        sanitizer_onnx_sha256=sha256_file(onnx_path),
        sanitizer_runtime="onnxruntime-fp32",
        bids_entity_labels={"sub": "001", "task": "motorimagery", "run": "12"},
        recording_file="stream://headset/001",
        recording_sha256=sha256_file(onnx_path),
        ttl_seconds=ttl_seconds,
        not_before_offset_seconds=not_before_offset_seconds,
        issued_at=issued_at,
        stream_mode=True,
    )
    return priv, pub, key_id, doc, secret_hex


def test_schema_key_roundtrip_and_signature_verification(tmp_path: Path) -> None:
    onnx_path = _make_dummy_onnx(tmp_path)
    priv, _, key_id, doc, _ = _issue_sample(tmp_path, onnx_path)

    priv_p, _, saved_key_id = save_keypair(priv, tmp_path / "keys", "sub001")
    assert saved_key_id == key_id
    loaded_priv = load_private_key(priv_p)
    assert loaded_priv.public_key().public_bytes_raw() == priv.public_key().public_bytes_raw()

    ncc_path = save_ncc(doc, tmp_path / "sub-001_task-mi_eeg.ncc")
    loaded = load_ncc(ncc_path)
    assert verify_ncc_signature(loaded, trusted_key_id=key_id) == key_id


def test_tamper_and_key_substitution_detection(tmp_path: Path) -> None:
    onnx_path = _make_dummy_onnx(tmp_path)
    _, _, key_id, doc, _ = _issue_sample(tmp_path, onnx_path)

    # 1. Tamper permitted_tasks without re-signing
    tampered = copy.deepcopy(doc)
    tampered["scope"]["permitted_tasks"].append("emotion_recognition:valence")
    with pytest.raises(NCCSignatureError):
        verify_ncc_signature(tampered)

    # 2. Tamper expires_at
    tampered_exp = copy.deepcopy(doc)
    tampered_exp["expires_at"] = "2099-01-01T00:00:00Z"
    with pytest.raises(NCCSignatureError):
        verify_ncc_signature(tampered_exp)

    # 3. Attacker swaps in their own Ed25519 key while keeping subject_key_id
    atk_priv, _, _ = generate_ed25519_keypair()
    unsigned = {k: v for k, v in doc.items() if k != "signature"}
    with pytest.raises(NCCSignatureError):
        sign_ncc_payload(unsigned, atk_priv)

    # 4. Attacker rewrites subject_key_id to their own key -> rejected by trusted_key_id check
    forged_doc = copy.deepcopy(unsigned)
    _, _, atk_key_id = generate_ed25519_keypair()
    atk_priv2, _, atk_key_id = generate_ed25519_keypair()
    forged_doc["subject"]["subject_key_id"] = atk_key_id
    signed_forged = sign_ncc_payload(forged_doc, atk_priv2)
    with pytest.raises(NCCSignatureError):
        verify_ncc_signature(signed_forged, trusted_key_id=key_id)

    # 5. Schema violation (unknown top-level property)
    bad_schema = copy.deepcopy(doc)
    bad_schema["extra_field"] = 123
    with pytest.raises(NCCSchemaError):
        validate_ncc_schema(bad_schema)


def test_expiry_and_not_before_enforcement(tmp_path: Path) -> None:
    onnx_path = _make_dummy_onnx(tmp_path)
    t_issue = datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc)
    _, _, _, doc, _ = _issue_sample(
        tmp_path,
        onnx_path,
        issued_at=t_issue,
        not_before_offset_seconds=60,
        ttl_seconds=600,
    )

    # Before not_before
    with pytest.raises(NCCExpiryError):
        verify_consent_manifest(
            doc,
            requested_task="motor_imagery:left_right",
            onnx_path=onnx_path,
            now=t_issue + timedelta(seconds=30),
        )

    # Inside [not_before, expires_at)
    ok = verify_consent_manifest(
        doc,
        requested_task="motor_imagery:left_right",
        onnx_path=onnx_path,
        now=t_issue + timedelta(seconds=120),
    )
    assert ok["valid"] is True

    # At/after expires_at
    with pytest.raises(NCCExpiryError):
        verify_consent_manifest(
            doc,
            requested_task="motor_imagery:left_right",
            onnx_path=onnx_path,
            now=t_issue + timedelta(seconds=600),
        )


def test_scope_and_prohibited_use_enforcement(tmp_path: Path) -> None:
    onnx_path = _make_dummy_onnx(tmp_path)
    t_issue = datetime.now(timezone.utc)
    _, _, _, doc, _ = _issue_sample(
        tmp_path,
        onnx_path,
        permitted_tasks=["motor_imagery:left_right", "aac:*"],
        issued_at=t_issue,
    )

    # Exact match and wildcard namespace match pass
    assert verify_consent_manifest(doc, "motor_imagery:left_right", onnx_path=onnx_path)["valid"]
    assert verify_consent_manifest(doc, "aac:binary_switch", onnx_path=onnx_path)["valid"]

    # Out-of-scope task rejected
    with pytest.raises(NCCScopeError):
        verify_consent_manifest(doc, "motor_imagery:4class", onnx_path=onnx_path)

    # Prohibited use rejected
    with pytest.raises(NCCScopeError):
        verify_consent_manifest(doc, "biometric_reidentification", onnx_path=onnx_path)

    # Raw EEG access rejected when allow_raw_eeg=False
    with pytest.raises(NCCScopeError):
        verify_consent_manifest(
            doc, "motor_imagery:left_right", onnx_path=onnx_path, request_raw_eeg=True
        )

    # Sampling rate above cap rejected
    with pytest.raises(NCCScopeError):
        verify_consent_manifest(doc, "motor_imagery:left_right", onnx_path=onnx_path, sfreq=512.0)


def test_preimage_and_signed_revocation_hashes(tmp_path: Path) -> None:
    onnx_path = _make_dummy_onnx(tmp_path)
    priv, _, _, doc, secret_hex = _issue_sample(tmp_path, onnx_path)
    crl_path = tmp_path / "crl.json"
    crl = RevocationRegistry(crl_path)

    # Wrong preimage must be rejected so attackers cannot DoS-revoke
    wrong_hex = "00" * 32
    with pytest.raises(NCCSignatureError):
        crl.revoke_by_preimage(
            doc["consent_id"], doc["revocation"]["revocation_hash"], wrong_hex
        )
    assert verify_consent_manifest(doc, "motor_imagery:left_right", revocation_registry=crl)["valid"]

    # Real preimage permanently revokes consent across persisted CRL reload
    crl.revoke_by_preimage(
        doc["consent_id"],
        doc["revocation"]["revocation_hash"],
        secret_hex,
        reason="emergency_kill_switch",
    )
    reloaded_crl = RevocationRegistry(crl_path)
    with pytest.raises(NCCRevokedError):
        verify_consent_manifest(
            doc, "motor_imagery:left_right", revocation_registry=reloaded_crl
        )

    # Second consent tested with Ed25519-signed revocation
    priv2, _, _, doc2, _ = _issue_sample(tmp_path, onnx_path)
    crl2 = RevocationRegistry(tmp_path / "crl2.json")
    with pytest.raises(NCCSignatureError):
        crl2.revoke_by_signature(doc2, priv)  # wrong key cannot revoke
    crl2.revoke_by_signature(doc2, priv2, reason="user_signed_revoke")
    with pytest.raises(NCCRevokedError):
        verify_consent_manifest(doc2, "motor_imagery:left_right", revocation_registry=crl2)


def test_runtime_onnx_integrity_and_midstream_revocation(tmp_path: Path) -> None:
    onnx_path = _make_dummy_onnx(tmp_path)
    _, _, _, doc, secret_hex = _issue_sample(tmp_path, onnx_path)
    crl = RevocationRegistry(tmp_path / "crl.json")

    # Tampered ONNX model blocked at runtime load
    bad_onnx = tmp_path / "tampered.onnx"
    bad_onnx.write_bytes(onnx_path.read_bytes() + b"\x00")
    with pytest.raises(NCCSanitizerIntegrityError):
        ConsentedSanitizerRuntime(doc, bad_onnx, revocation_registry=crl)

    runtime = ConsentedSanitizerRuntime(doc, onnx_path, revocation_registry=crl, intra_threads=4)
    rng = np.random.default_rng(7)
    win = rng.normal(0.0, 20.0, size=(64, 640)).astype(np.float32)

    san_w, receipt = runtime.sanitize_window(win, requested_task="motor_imagery:left_right")
    assert san_w.shape == (1, 64, 640)
    assert receipt["latency_ms"] < 20.0
    assert receipt["output_sha256"].startswith("sha256:")

    # Revoking mid-stream blocks the very next window immediately
    crl.revoke_by_preimage(doc["consent_id"], doc["revocation"]["revocation_hash"], secret_hex)
    with pytest.raises(NCCRevokedError):
        runtime.sanitize_window(win, requested_task="motor_imagery:left_right")


def test_bids_export_integrity_and_edf_roundtrip(tmp_path: Path) -> None:
    onnx_path = _make_dummy_onnx(tmp_path)
    priv, _, key_id, _, _ = _issue_sample(tmp_path, onnx_path)
    crl = RevocationRegistry(tmp_path / "crl.json")

    rng = np.random.default_rng(11)
    san_windows = rng.normal(0.0, 1.0, size=(4, 64, 640)).astype(np.float32)
    bids_root = tmp_path / "bids_dataset"
    res = export_bids_sanitized_recording(
        bids_root=bids_root,
        subject_label="001",
        task_label="motorimagery",
        run_label="12",
        sanitized_windows=san_windows,
        event_labels=["left_fist", "right_fist", "left_fist", "right_fist"],
        private_key=priv,
        onnx_path=onnx_path,
        permitted_tasks=["motor_imagery:left_right"],
        sanitizer_runtime="onnxruntime-fp32",
    )

    # Verify EDF loads cleanly via MNE
    raw = mne.io.read_raw_edf(res["edf_file"], preload=False, verbose="ERROR")
    assert len(raw.ch_names) == 64
    assert raw.info["sfreq"] == 160.0
    assert raw.n_times == 4 * 640

    # Verify _eeg.json synchronization & BIDS verification pass
    eeg_meta = json.loads(Path(res["eeg_json"]).read_text(encoding="utf-8"))
    assert eeg_meta["NeuralConsentContainer"]["RevocationHash"] == res["revocation_hash"]
    assert verify_bids_recording(
        Path(res["ncc_file"]),
        requested_task="motor_imagery:left_right",
        revocation_registry=crl,
        onnx_path=onnx_path,
        trusted_key_id=key_id,
    )["valid"]

    # Tampering with EDF recording invalidates BIDS binding
    edf_p = Path(res["edf_file"])
    data = bytearray(edf_p.read_bytes())
    data[-1] ^= 0xFF
    edf_p.write_bytes(bytes(data))
    with pytest.raises(NCCSanitizerIntegrityError):
        verify_bids_recording(
            Path(res["ncc_file"]),
            requested_task="motor_imagery:left_right",
            revocation_registry=crl,
            onnx_path=onnx_path,
        )
