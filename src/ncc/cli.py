"""CLI for .ncc (Neural Consent Container) keygen, signing, verification, revocation, and BIDS export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import DEMO_SUBSET_PATH, OUTPUTS_DIR, PROCESSED_DIR, ensure_dirs
from src.dataset import EEGBCIMemmapStore, build_split, normalize_windows
from src.export_onnx import make_cpu_session
from src.ncc.bids import export_bids_sanitized_recording, verify_bids_recording
from src.ncc.crypto import (
    generate_ed25519_keypair,
    load_private_key,
    save_keypair,
    sha256_file,
)
from src.ncc.revocation import RevocationRegistry
from src.ncc.runtime import ConsentedSanitizerRuntime, verify_consent_manifest
from src.ncc.schema import issue_ncc_consent, load_ncc, save_ncc
from src.preprocess import load_edf_windows


def cmd_keygen(args: argparse.Namespace) -> None:
    priv, _, _ = generate_ed25519_keypair()
    priv_path, pub_path, key_id = save_keypair(priv, Path(args.out_dir), args.name)
    print(json.dumps({"key_id": key_id, "private_pem": str(priv_path), "public_pem": str(pub_path)}, indent=2))


def cmd_issue(args: argparse.Namespace) -> None:
    priv = load_private_key(Path(args.priv_key))
    onnx_sha = sha256_file(Path(args.onnx))
    rec_sha = sha256_file(Path(args.recording)) if args.recording and Path(args.recording).is_file() else sha256_file(Path(args.onnx))
    doc, secret_hex = issue_ncc_consent(
        private_key=priv,
        bids_subject_id=args.subject,
        app_id=args.app_id,
        purpose=args.purpose,
        permitted_tasks=args.tasks,
        sanitizer_model_id=args.model_id,
        sanitizer_onnx_sha256=onnx_sha,
        sanitizer_runtime=args.runtime,
        bids_entity_labels={"sub": args.subject.replace("sub-", ""), "task": "motorimagery"},
        recording_file=Path(args.recording).name if args.recording else "stream://live-eeg",
        recording_sha256=rec_sha,
        ttl_seconds=args.ttl,
        stream_mode=args.recording is None,
    )
    save_ncc(doc, Path(args.out))
    print(
        json.dumps(
            {
                "ncc_file": args.out,
                "consent_id": doc["consent_id"],
                "revocation_hash": doc["revocation"]["revocation_hash"],
                "revocation_secret_hex": secret_hex,
                "expires_at": doc["expires_at"],
            },
            indent=2,
        )
    )


def cmd_verify(args: argparse.Namespace) -> None:
    crl = RevocationRegistry(Path(args.crl)) if args.crl else None
    onnx_path = Path(args.onnx) if args.onnx else None
    if args.bids:
        res = verify_bids_recording(
            Path(args.ncc),
            requested_task=args.task,
            revocation_registry=crl,
            onnx_path=onnx_path,
        )
    else:
        doc = load_ncc(Path(args.ncc))
        res = verify_consent_manifest(
            doc,
            requested_task=args.task,
            revocation_registry=crl,
            onnx_path=onnx_path,
        )
    print(json.dumps(res, indent=2))


def cmd_revoke(args: argparse.Namespace) -> None:
    doc = load_ncc(Path(args.ncc))
    crl = RevocationRegistry(Path(args.crl))
    if args.preimage:
        entry = crl.revoke_by_preimage(
            consent_id=doc["consent_id"],
            revocation_hash=doc["revocation"]["revocation_hash"],
            preimage_hex=args.preimage,
            reason=args.reason,
        )
    elif args.priv_key:
        priv = load_private_key(Path(args.priv_key))
        entry = crl.revoke_by_signature(doc, priv, reason=args.reason)
    else:
        raise SystemExit("Specify either --preimage or --priv-key to revoke.")
    print(json.dumps(entry, indent=2))


def cmd_sanitize(args: argparse.Namespace) -> None:
    """Sanitize a raw EDF recording locally via ONNX and emit a BIDS derivative + .ncc sidecar."""
    priv = load_private_key(Path(args.priv_key))
    onnx_path = Path(args.onnx)
    wins_uv, t_lbl, guessed_run, subj_num = load_edf_windows(Path(args.edf))
    wins_norm = normalize_windows(wins_uv, norm="channel_zscore")

    sess = make_cpu_session(onnx_path, intra_threads=4)
    sanitized = sess.run(["eeg_sanitized"], {"eeg_raw": wins_norm})[0]

    lbl_map = {0: "left_fist", 1: "right_fist", 2: "both_fists", 3: "both_feet", 4: "rest"}
    ev_names = [lbl_map.get(int(v), "rest") for v in t_lbl]
    sub_label = args.subject or (f"{subj_num:03d}" if subj_num is not None else "001")
    run_label = args.run or f"{guessed_run:02d}"

    res = export_bids_sanitized_recording(
        bids_root=Path(args.out_dir),
        subject_label=sub_label.replace("sub-", ""),
        task_label=args.task_name,
        run_label=run_label,
        sanitized_windows=sanitized,
        event_labels=ev_names,
        private_key=priv,
        onnx_path=onnx_path,
        permitted_tasks=args.tasks,
        sanitizer_runtime="onnxruntime-int8" if "int8" in onnx_path.name.lower() else "onnxruntime-fp32",
        ttl_seconds=args.ttl,
    )
    print(json.dumps(res, indent=2))


def cmd_demo_bids(args: argparse.Namespace) -> None:
    """End-to-end demo: sanitize Subject S001 unseen run 12 via INT8 ONNX and wrap in BIDS + .ncc."""
    ensure_dirs()
    out_root = Path(args.out_dir)
    onnx_path = Path(args.onnx)
    priv, _, key_id = generate_ed25519_keypair()
    keys_dir = out_root / "_keys"
    save_keypair(priv, keys_dir, "sub-001")

    if (PROCESSED_DIR / "signals.dat").is_file() and (PROCESSED_DIR / "preprocess_summary.json").is_file():
        store = EEGBCIMemmapStore()
        sp_m2 = build_split(store, "mi_2class_run_disjoint")
        s001_mask = store.meta["subject_id"][sp_m2.test_idx] == 0
        sel_idx = sp_m2.test_idx[s001_mask]
        raw_windows = store.get_normalized_batch(sel_idx, norm="channel_zscore")
        raw_labels = [
            "left_fist" if int(store.meta["task_label"][i]) == 0 else "right_fist"
            for i in sel_idx
        ]
    else:
        import numpy as np

        demo = np.load(DEMO_SUBSET_PATH)
        mask = (demo["subject_id"] == 0) & (demo["run"] == 12) & np.isin(demo["task_label"], [0, 1])
        sel_idx = np.flatnonzero(mask)
        raw_windows = normalize_windows(
            np.array(demo["signals"][sel_idx], dtype=np.float32), norm="channel_zscore"
        )
        raw_labels = [
            "left_fist" if int(demo["task_label"][i]) == 0 else "right_fist"
            for i in sel_idx
        ]

    onnx_sha = sha256_file(onnx_path)
    stream_doc, stream_secret = issue_ncc_consent(
        private_key=priv,
        bids_subject_id="sub-001",
        app_id="aac-motor-cursor-v1",
        purpose="Local 2-class motor imagery AAC cursor control",
        permitted_tasks=["motor_imagery:left_right"],
        sanitizer_model_id="signal-sanitizer-v1",
        sanitizer_onnx_sha256=onnx_sha,
        sanitizer_runtime="onnxruntime-int8",
        bids_entity_labels={"sub": "001", "task": "motorimagery", "run": "12"},
        recording_file="stream://eegmmidb/S001R12",
        recording_sha256=onnx_sha,
        stream_mode=True,
        ttl_seconds=3600,
        privacy_attestation={
            "cohort_subjects": 109,
            "raw_subject_id_acc": 0.9914,
            "sanitized_frozen_subject_id_acc": 0.0065,
            "sanitized_adaptive_subject_id_acc": 0.0851,
            "retained_mi_acc": 0.7348,
        },
    )

    crl = RevocationRegistry(out_root / "crl.json")
    runtime = ConsentedSanitizerRuntime(stream_doc, onnx_path, revocation_registry=crl)

    sanitized_list = []
    latencies = []
    for w in raw_windows:
        san_w, receipt = runtime.sanitize_window(
            w, requested_task="motor_imagery:left_right", already_normalized=True
        )
        sanitized_list.append(san_w[0])
        latencies.append(receipt["latency_ms"])

    import numpy as np

    sanitized_arr = np.stack(sanitized_list, axis=0)
    bids_res = export_bids_sanitized_recording(
        bids_root=out_root,
        subject_label="001",
        task_label="motorimagery",
        run_label="12",
        sanitized_windows=sanitized_arr,
        event_labels=raw_labels,
        private_key=priv,
        onnx_path=onnx_path,
        permitted_tasks=["motor_imagery:left_right"],
        sanitizer_runtime="onnxruntime-int8",
        privacy_attestation=stream_doc["sanitization"]["privacy_attestation"],
        crl_uri="file://crl.json",
    )
    verified = verify_bids_recording(
        Path(bids_res["ncc_file"]),
        requested_task="motor_imagery:left_right",
        revocation_registry=crl,
        onnx_path=onnx_path,
        trusted_key_id=key_id,
    )

    # Demonstrate instant preimage revocation blocking subsequent access
    crl.revoke_by_preimage(
        stream_doc["consent_id"],
        stream_doc["revocation"]["revocation_hash"],
        stream_secret,
        reason="session_ended_by_user",
    )
    blocked_after_revoke = False
    try:
        runtime.sanitize_window(
            raw_windows[0], requested_task="motor_imagery:left_right", already_normalized=True
        )
    except Exception:
        blocked_after_revoke = True

    print(
        json.dumps(
            {
                "subject": "S001",
                "n_windows_sanitized": len(sanitized_list),
                "mean_onnx_latency_ms": round(sum(latencies) / len(latencies), 4),
                "max_onnx_latency_ms": round(max(latencies), 4),
                "bids_export": bids_res,
                "bids_verified": verified,
                "stream_revocation_blocked": blocked_after_revoke,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="CortexVeil .ncc Neural Consent Container CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_kg = sub.add_parser("keygen", help="Generate Ed25519 subject keypair")
    p_kg.add_argument("--out-dir", required=True)
    p_kg.add_argument("--name", default="subject")
    p_kg.set_defaults(func=cmd_keygen)

    p_sn = sub.add_parser("sanitize", help="Sanitize an EDF recording via ONNX and export signed BIDS + .ncc")
    p_sn.add_argument("--edf", required=True)
    p_sn.add_argument("--priv-key", required=True)
    p_sn.add_argument("--out-dir", required=True)
    p_sn.add_argument("--onnx", default=str(OUTPUTS_DIR / "onnx" / "sanitizer_int8.onnx"))
    p_sn.add_argument("--subject", default=None)
    p_sn.add_argument("--task-name", default="motorimagery")
    p_sn.add_argument("--run", default=None)
    p_sn.add_argument("--tasks", nargs="+", default=["motor_imagery:left_right"])
    p_sn.add_argument("--ttl", type=int, default=86400)
    p_sn.set_defaults(func=cmd_sanitize)

    p_is = sub.add_parser("issue", aliases=["sign"], help="Issue and Ed25519-sign an .ncc consent manifest")
    p_is.add_argument("--priv-key", required=True)
    p_is.add_argument("--subject", default="sub-001")
    p_is.add_argument("--app-id", default="aac-motor-cursor-v1")
    p_is.add_argument("--purpose", default="Motor imagery BCI control")
    p_is.add_argument("--tasks", nargs="+", default=["motor_imagery:left_right"])
    p_is.add_argument("--model-id", default="signal-sanitizer-v1")
    p_is.add_argument("--onnx", default=str(OUTPUTS_DIR / "onnx" / "sanitizer_int8.onnx"))
    p_is.add_argument("--runtime", default="onnxruntime-int8")
    p_is.add_argument("--recording", default=None)
    p_is.add_argument("--ttl", type=int, default=86400)
    p_is.add_argument("--out", required=True)
    p_is.set_defaults(func=cmd_issue)

    p_vf = sub.add_parser("verify", help="Verify .ncc manifest (and BIDS recording)")
    p_vf.add_argument("--ncc", required=True)
    p_vf.add_argument("--task", required=True)
    p_vf.add_argument("--crl", default=None)
    p_vf.add_argument("--onnx", default=None)
    p_vf.add_argument("--bids", action="store_true")
    p_vf.set_defaults(func=cmd_verify)

    p_rv = sub.add_parser("revoke", help="Revoke .ncc via preimage or Ed25519 signature")
    p_rv.add_argument("--ncc", required=True)
    p_rv.add_argument("--crl", required=True)
    p_rv.add_argument("--preimage", default=None)
    p_rv.add_argument("--priv-key", default=None)
    p_rv.add_argument("--reason", default="user_revoked")
    p_rv.set_defaults(func=cmd_revoke)

    p_dm = sub.add_parser("demo-bids", help="Run end-to-end S001 BIDS + INT8 ONNX + .ncc demo")
    p_dm.add_argument("--out-dir", default=str(OUTPUTS_DIR / "bids_demo"))
    p_dm.add_argument("--onnx", default=str(OUTPUTS_DIR / "onnx" / "sanitizer_int8.onnx"))
    p_dm.set_defaults(func=cmd_demo_bids)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
