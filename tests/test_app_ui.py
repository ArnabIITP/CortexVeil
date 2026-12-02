"""Headless Streamlit AppTest and CLI sanitize checks for CortexVeil."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.config import MNE_DATA_DIR, OUTPUTS_DIR, ROOT_DIR
from src.ncc import generate_ed25519_keypair, save_keypair, verify_bids_recording


def test_app_has_no_emojis_and_renders_cortexveil() -> None:
    app_src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    for ch in app_src:
        assert ord(ch) < 0x1F300, f"Unexpected emoji character {ch!r} found in app.py"
    assert "CortexVeil" in app_src
    assert "NeuroShield" not in app_src
    assert "\u2014" not in app_src and "\u2013" not in app_src


def test_streamlit_app_firewall_toggle_and_revocation() -> None:
    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    metrics_on = {m.label: m.value for m in at.metric}
    assert any("Subject-ID Leakage" in k for k in metrics_on)
    id_key = next(k for k in metrics_on if "Subject-ID Leakage" in k)
    assert float(metrics_on[id_key].rstrip("%")) <= 15.0
    assert float(metrics_on["ONNX CPU Latency"].split()[0]) < 20.0

    fw_radio = next(r for r in at.radio if r.label == "On-Device Privacy Firewall Mode")
    fw_radio.set_value("OFF (Raw EEG)").run()
    assert not at.exception
    metrics_off = {m.label: m.value for m in at.metric}
    assert float(metrics_off[id_key].rstrip("%")) >= 85.0

    fw_radio = next(r for r in at.radio if r.label == "On-Device Privacy Firewall Mode")
    fw_radio.set_value("ON - INT8 ONNX").run()
    assert not at.exception
    metrics_restored = {m.label: m.value for m in at.metric}
    assert float(metrics_restored[id_key].rstrip("%")) <= 15.0

    revoke_btn = next(b for b in at.button if b.label == "Revoke")
    revoke_btn.click().run()
    assert not at.exception
    assert len(at.warning) >= 1

    issue_btn = next(b for b in at.button if b.label == "Issue")
    issue_btn.click().run()
    assert not at.exception
    assert len(at.metric) >= 4


def test_cli_sanitize_and_verify_roundtrip(tmp_path: Path) -> None:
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

    priv, _, key_id = generate_ed25519_keypair()
    priv_path, _, _ = save_keypair(priv, tmp_path / "keys", "sub001")
    out_bids = tmp_path / "bids_out"
    onnx_path = OUTPUTS_DIR / "onnx" / "sanitizer_int8.onnx"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.ncc.cli",
            "sanitize",
            "--edf",
            str(edf_path),
            "--priv-key",
            str(priv_path),
            "--out-dir",
            str(out_bids),
            "--onnx",
            str(onnx_path),
            "--tasks",
            "motor_imagery:left_right",
        ],
        check=True,
        cwd=str(ROOT_DIR),
    )

    ncc_files = list(out_bids.rglob("*_eeg.ncc"))
    assert len(ncc_files) == 1
    res = verify_bids_recording(
        ncc_files[0],
        requested_task="motor_imagery:left_right",
        onnx_path=onnx_path,
        trusted_key_id=key_id,
    )
    assert res["valid"] is True
