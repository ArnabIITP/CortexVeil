"""Tests for the DashboardEngine real-time firewall toggle, EDF upload, and .ncc consent gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import MNE_DATA_DIR
from src.dashboard_backend import DashboardEngine
from src.ncc import (
    NCCExpiryError,
    NCCRevokedError,
    NCCSanitizerIntegrityError,
    NCCScopeError,
    RevocationRegistry,
)


def test_dashboard_subject_firewall_toggle_and_consent_gate(tmp_path: Path) -> None:
    engine = DashboardEngine()
    batch = engine.get_subject_batch(15, run_filter="Run 12 (Left vs Right Fist)")
    assert batch.subject_idx == 14
    assert batch.windows_norm.shape[1:] == (64, 640)
    assert len(batch.windows_norm) >= 15

    bundle = engine.issue_session_consent(
        subject_label="S015",
        firewall_mode="ON - INT8 ONNX",
        permitted_tasks=["motor_imagery:left_right"],
    )
    crl = RevocationRegistry(tmp_path / "crl.json")

    raw_res = engine.run_firewall_and_decode(
        batch=batch,
        window_idx=0,
        firewall_mode="OFF (Raw EEG)",
        requested_task="motor_imagery:left_right",
        consent_doc=bundle["doc"],
        crl=crl,
    )
    san_i8 = engine.run_firewall_and_decode(
        batch=batch,
        window_idx=0,
        firewall_mode="ON - INT8 ONNX",
        requested_task="motor_imagery:left_right",
        consent_doc=bundle["doc"],
        crl=crl,
    )
    # Using an INT8-pinned consent manifest with FP32 ONNX must fail hash pinning
    with pytest.raises(NCCSanitizerIntegrityError):
        engine.run_firewall_and_decode(
            batch=batch,
            window_idx=0,
            firewall_mode="ON - FP32 ONNX",
            requested_task="motor_imagery:left_right",
            consent_doc=bundle["doc"],
            crl=crl,
        )

    bundle_f32 = engine.issue_session_consent(
        subject_label="S015",
        firewall_mode="ON - FP32 ONNX",
        permitted_tasks=["motor_imagery:left_right"],
    )
    san_f32 = engine.run_firewall_and_decode(
        batch=batch,
        window_idx=0,
        firewall_mode="ON - FP32 ONNX",
        requested_task="motor_imagery:left_right",
        consent_doc=bundle_f32["doc"],
        crl=crl,
    )

    assert raw_res["id_run_acc"] is not None and raw_res["id_run_acc"] >= 0.85
    assert san_i8["id_run_acc"] is not None and san_i8["id_run_acc"] <= 0.15
    assert san_f32["id_run_acc"] is not None and san_f32["id_run_acc"] <= 0.15
    assert san_i8["sanitize_ms"] < 20.0
    assert san_f32["sanitize_ms"] < 20.0
    assert san_i8["mi2_run_acc"] is not None and san_i8["mi2_run_acc"] >= 0.55

    # Prohibited / out-of-scope task blocked
    with pytest.raises(NCCScopeError):
        engine.run_firewall_and_decode(
            batch=batch,
            window_idx=0,
            firewall_mode="ON - INT8 ONNX",
            requested_task="biometric_reidentification",
            consent_doc=bundle["doc"],
            crl=crl,
        )

    # Raw EEG access blocked when allow_raw_eeg=False
    with pytest.raises(NCCScopeError):
        engine.run_firewall_and_decode(
            batch=batch,
            window_idx=0,
            firewall_mode="OFF (Raw EEG)",
            requested_task="motor_imagery:left_right",
            consent_doc=bundle["doc"],
            crl=crl,
            request_raw_eeg=True,
        )

    # Preimage revocation immediately blocks
    crl.revoke_by_preimage(
        bundle["doc"]["consent_id"],
        bundle["doc"]["revocation"]["revocation_hash"],
        bundle["revocation_secret_hex"],
    )
    with pytest.raises(NCCRevokedError):
        engine.run_firewall_and_decode(
            batch=batch,
            window_idx=0,
            firewall_mode="ON - INT8 ONNX",
            requested_task="motor_imagery:left_right",
            consent_doc=bundle["doc"],
            crl=crl,
        )

    # Expired consent immediately blocks
    exp_bundle = engine.issue_session_consent(
        subject_label="S015",
        firewall_mode="ON - INT8 ONNX",
        permitted_tasks=["motor_imagery:left_right"],
        expires_immediately=True,
    )
    with pytest.raises(NCCExpiryError):
        engine.run_firewall_and_decode(
            batch=batch,
            window_idx=0,
            firewall_mode="ON - INT8 ONNX",
            requested_task="motor_imagery:left_right",
            consent_doc=exp_bundle["doc"],
            crl=RevocationRegistry(tmp_path / "crl2.json"),
        )


def test_dashboard_uploaded_edf_parsing(tmp_path: Path) -> None:
    edf_path = (
        MNE_DATA_DIR
        / "MNE-eegbci-data"
        / "files"
        / "eegmmidb"
        / "1.0.0"
        / "S001"
        / "S001R12.edf"
    )
    if not edf_path.is_file():
        return

    engine = DashboardEngine()
    batch = engine.load_uploaded_edf(edf_path.read_bytes(), edf_path.name)
    assert batch.subject_idx == 0
    assert batch.windows_norm.shape[1:] == (64, 640)
    assert len(batch.windows_norm) >= 20

    bundle = engine.issue_session_consent(
        subject_label="S001",
        firewall_mode="ON - INT8 ONNX",
        permitted_tasks=["motor_imagery:left_right"],
    )
    crl = RevocationRegistry(tmp_path / "crl.json")
    san = engine.run_firewall_and_decode(
        batch=batch,
        window_idx=0,
        firewall_mode="ON - INT8 ONNX",
        requested_task="motor_imagery:left_right",
        consent_doc=bundle["doc"],
        crl=crl,
    )
    assert san["id_run_acc"] is not None and san["id_run_acc"] <= 0.15
    assert san["sanitize_ms"] < 20.0


def test_dashboard_demo_fallback_when_signals_dat_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.dashboard_backend as db_mod

    monkeypatch.setattr(db_mod, "PROCESSED_DIR", tmp_path)
    engine = db_mod.DashboardEngine()
    assert engine.using_demo_fallback is True
    assert engine.available_subjects == [1, 4, 15]

    batch = engine.get_subject_batch(
        15, run_filter="Run 12 (Left vs Right Fist)", active_mi_only=True
    )
    assert len(batch.windows_norm) == 15
    bundle = engine.issue_session_consent(
        subject_label="S015",
        firewall_mode="ON - INT8 ONNX",
        permitted_tasks=["motor_imagery:left_right"],
    )
    crl = RevocationRegistry(tmp_path / "crl_demo.json")
    raw_res = engine.run_firewall_and_decode(
        batch=batch,
        window_idx=0,
        firewall_mode="OFF (Raw EEG)",
        requested_task="motor_imagery:left_right",
        consent_doc=bundle["doc"],
        crl=crl,
    )
    san_i8 = engine.run_firewall_and_decode(
        batch=batch,
        window_idx=0,
        firewall_mode="ON - INT8 ONNX",
        requested_task="motor_imagery:left_right",
        consent_doc=bundle["doc"],
        crl=crl,
    )
    assert raw_res["id_run_acc"] is not None and raw_res["id_run_acc"] >= 0.85
    assert san_i8["id_run_acc"] is not None and san_i8["id_run_acc"] <= 0.15
    assert san_i8["mi2_run_acc"] is not None and san_i8["mi2_run_acc"] >= 0.55
