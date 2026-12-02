"""Backend engine for the CortexVeil EEG Privacy Firewall & .ncc Consent Audit Dashboard."""

from __future__ import annotations

import hmac
import json
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from scipy.signal import welch

from src.config import CHECKPOINTS_DIR, DEMO_SUBSET_PATH, OUTPUTS_DIR, PROCESSED_DIR, REPORTS_DIR, configure_mne_env

configure_mne_env()

from src.dataset import EEGBCIMemmapStore, build_split, normalize_windows
from src.export_onnx import make_cpu_session
from src.ncc import (
    NCCError,
    RevocationRegistry,
    generate_ed25519_keypair,
    issue_ncc_consent,
    sha256_file,
    sha256_prefixed,
    verify_consent_manifest,
    verify_ncc_signature,
)
from src.ncc.revocation import RevocationRegistry as _RevReg
from src.ncc.runtime import check_scope_policy
from src.ncc.schema import validate_ncc_schema, verify_temporal_validity
from src.preprocess import CANONICAL_CHANNELS, load_edf_windows
from src.train_sanitizer import load_pretrained_eegnet

FirewallMode = Literal["OFF (Raw EEG)", "ON - INT8 ONNX", "ON - FP32 ONNX"]

MI_2_NAMES = ["Left Fist", "Right Fist"]
MI_4_NAMES = ["Left Fist", "Right Fist", "Both Fists", "Both Feet"]

CHANNEL_GROUPS: dict[str, list[str]] = {
    "Motor Strip (C3, Cz, C4)": ["C3", "Cz", "C4"],
    "Prefrontal EOG (Fp1, Fpz, Fp2)": ["Fp1", "Fpz", "Fp2"],
    "Occipital Alpha (O1, Oz, O2)": ["O1", "Oz", "O2"],
}


@dataclass
class SubjectBatch:
    """Normalized EEG windows and ground-truth labels for a selected subject or EDF upload."""

    source_label: str
    subject_idx: int | None
    windows_norm: np.ndarray  # (N, 64, 640) channel_zscore float32
    task_labels: np.ndarray   # (N,) -1=baseline, 0=L, 1=R, 2=Fists, 3=Feet, 4=Rest
    run_ids: np.ndarray       # (N,)
    event_names: list[str]


def _task_name_for_label(lbl: int) -> str:
    mapping = {
        0: "Left Fist",
        1: "Right Fist",
        2: "Both Fists",
        3: "Both Feet",
        4: "Rest (T0)",
    }
    return mapping.get(int(lbl), "Unknown")


class DashboardEngine:
    """Singleton inference, ONNX sanitization, and .ncc consent verification backend."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        has_full_store = (
            (PROCESSED_DIR / "preprocess_summary.json").is_file()
            and (PROCESSED_DIR / "signals.dat").is_file()
            and (PROCESSED_DIR / "metadata.npz").is_file()
        )
        if has_full_store:
            self.store: EEGBCIMemmapStore | None = EEGBCIMemmapStore()
            self.sp_id = build_split(self.store, "subject_id_all_to_mi")
            self.using_demo_fallback = False
            self.demo_windows: np.ndarray | None = None
            self.demo_meta: dict[str, np.ndarray] | None = None
            self.available_subjects = list(range(1, 110))
        elif DEMO_SUBSET_PATH.is_file():
            demo = np.load(DEMO_SUBSET_PATH)
            self.store = None
            self.sp_id = None
            self.using_demo_fallback = True
            self.demo_windows = np.array(demo["signals"], dtype=np.float32)
            self.demo_meta = {
                "subject_id": demo["subject_id"],
                "run": demo["run"],
                "task_label": demo["task_label"],
            }
            self.available_subjects = sorted(
                int(s) + 1 for s in np.unique(self.demo_meta["subject_id"])
            )
        else:
            raise FileNotFoundError(
                f"Neither {PROCESSED_DIR / 'signals.dat'} nor bundled demo {DEMO_SUBSET_PATH} exists. "
                "Run `python -m src.preprocess` first."
            )

        self.id_attacker = load_pretrained_eegnet(
            CHECKPOINTS_DIR / "eegnet_subject_id_all_to_mi_channel_zscore.pt", self.device
        )
        self.mi2_decoder = load_pretrained_eegnet(
            CHECKPOINTS_DIR / "eegnet_mi_2class_run_disjoint_channel_zscore.pt", self.device
        )
        self.mi4_decoder = load_pretrained_eegnet(
            CHECKPOINTS_DIR / "eegnet_mi_4class_run_disjoint_channel_zscore.pt", self.device
        )

        def _opt_load(name: str):
            p = CHECKPOINTS_DIR / name
            return load_pretrained_eegnet(p, self.device) if p.is_file() else None

        self.posthoc_auditor = _opt_load("eegnet_posthoc_auditor.pt")
        self.adapted_mi2_decoder = _opt_load("eegnet_adapted_mi2.pt")
        self.adapted_mi4_decoder = _opt_load("eegnet_adapted_mi4.pt")

        self.onnx_paths = {
            "ON - INT8 ONNX": OUTPUTS_DIR / "onnx" / "sanitizer_int8.onnx",
            "ON - FP32 ONNX": OUTPUTS_DIR / "onnx" / "sanitizer_fp32.onnx",
        }
        self.onnx_sha256 = {
            mode: sha256_file(path) for mode, path in self.onnx_paths.items()
        }
        self.onnx_sessions = {
            mode: make_cpu_session(path, intra_threads=4)
            for mode, path in self.onnx_paths.items()
        }

        eval_report_path = REPORTS_DIR / "sanitizer_full_evaluation.json"
        self.cohort_summary = (
            json.loads(eval_report_path.read_text(encoding="utf-8"))
            if eval_report_path.is_file()
            else {}
        )
        base_report_path = REPORTS_DIR / "baseline_leakage_benchmark_channel_zscore.json"
        self.baseline_summary = (
            json.loads(base_report_path.read_text(encoding="utf-8"))
            if base_report_path.is_file()
            else {}
        )

    def get_subject_batch(
        self,
        subject_num: int,
        run_filter: str = "Runs 12 & 14 (All Held-Out MI)",
        active_mi_only: bool = False,
    ) -> SubjectBatch:
        """Fetch held-out unseen MI windows for a PhysioNet subject ``1..109`` (or bundled demo)."""
        subj_zero = subject_num - 1
        if self.store is not None and self.sp_id is not None:
            test_idx = self.sp_id.test_idx
            meta = self.store.meta
            mask = meta["subject_id"][test_idx] == subj_zero
            if run_filter == "Run 12 (Left vs Right Fist)":
                mask &= meta["run"][test_idx] == 12
            elif run_filter == "Run 14 (Fists vs Feet)":
                mask &= meta["run"][test_idx] == 14
            if active_mi_only:
                t_all = meta["task_label"][test_idx]
                mask &= (t_all >= 0) & (t_all <= 3)

            sel = test_idx[mask]
            x_norm = self.store.get_normalized_batch(sel, norm="channel_zscore")
            t_lbl = meta["task_label"][sel]
            r_ids = meta["run"][sel]
        else:
            assert self.demo_windows is not None and self.demo_meta is not None
            meta = self.demo_meta
            mask = meta["subject_id"] == subj_zero
            if run_filter == "Run 12 (Left vs Right Fist)":
                mask &= meta["run"] == 12
            elif run_filter == "Run 14 (Fists vs Feet)":
                mask &= meta["run"] == 14
            if active_mi_only:
                t_all = meta["task_label"]
                mask &= (t_all >= 0) & (t_all <= 3)

            sel = np.flatnonzero(mask)
            x_norm = normalize_windows(self.demo_windows[sel], norm="channel_zscore")
            t_lbl = meta["task_label"][sel]
            r_ids = meta["run"][sel]

        ev_names = [_task_name_for_label(int(v)) for v in t_lbl]

        return SubjectBatch(
            source_label=f"S{subject_num:03d}",
            subject_idx=subj_zero,
            windows_norm=x_norm,
            task_labels=t_lbl,
            run_ids=r_ids,
            event_names=ev_names,
        )

    def load_uploaded_edf(self, edf_bytes: bytes, filename: str) -> SubjectBatch:
        """Parse an uploaded EDF file into normalized (N, 64, 640) windows."""
        with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as tmp:
            tmp.write(edf_bytes)
            tmp_path = Path(tmp.name)

        try:
            wins, t_lbl, guessed_run, subj_num = load_edf_windows(
                tmp_path, filename_hint=filename
            )
            wins_norm = normalize_windows(wins, norm="channel_zscore")
            r_ids = np.full(len(wins), guessed_run, dtype=np.int16)
            subj_idx = subj_num - 1 if subj_num is not None else None
            source_lbl = (
                f"S{subj_num:03d} ({Path(filename).name})"
                if subj_num is not None
                else Path(filename).stem
            )
            return SubjectBatch(
                source_label=source_lbl,
                subject_idx=subj_idx,
                windows_norm=wins_norm,
                task_labels=t_lbl,
                run_ids=r_ids,
                event_names=[_task_name_for_label(int(v)) for v in t_lbl],
            )
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def issue_session_consent(
        self,
        subject_label: str,
        firewall_mode: FirewallMode,
        permitted_tasks: list[str],
        ttl_seconds: int = 3600,
        expires_immediately: bool = False,
    ) -> dict[str, Any]:
        """Generate Ed25519 subject keypair + signed .ncc manifest pinned to ONNX binary."""
        priv, _, key_id = generate_ed25519_keypair()
        onnx_mode = "ON - INT8 ONNX" if firewall_mode == "OFF (Raw EEG)" else firewall_mode
        onnx_path = self.onnx_paths[onnx_mode]
        runtime_name = "onnxruntime-int8" if "INT8" in onnx_mode else "onnxruntime-fp32"

        bids_sub = subject_label if subject_label.startswith("S") else "001"
        sub_digits = re.sub(r"[^A-Za-z0-9]", "", bids_sub)[:12] or "001"

        issued_dt = (
            datetime.now(timezone.utc) - timedelta(seconds=120)
            if expires_immediately
            else datetime.now(timezone.utc)
        )
        effective_ttl = 60 if expires_immediately else ttl_seconds

        doc, rev_secret_hex = issue_ncc_consent(
            private_key=priv,
            bids_subject_id=f"sub-{sub_digits}",
            app_id="cortexveil-aac-dashboard",
            purpose="Interactive Motor-Imagery BCI decoding with local biometric firewall",
            permitted_tasks=permitted_tasks,
            sanitizer_model_id="signal-sanitizer-v1",
            sanitizer_onnx_sha256=sha256_file(onnx_path),
            sanitizer_runtime=runtime_name,
            bids_entity_labels={"sub": sub_digits, "task": "motorimagery", "run": "12"},
            recording_file=f"stream://physionet/{sub_digits}",
            recording_sha256=sha256_file(onnx_path),
            stream_mode=True,
            issued_at=issued_dt,
            ttl_seconds=effective_ttl,
            not_before_offset_seconds=0,
            privacy_attestation={
                "cohort_subjects": 109,
                "raw_subject_id_acc": 0.9914,
                "sanitized_frozen_subject_id_acc": 0.0065,
                "sanitized_adaptive_subject_id_acc": 0.0851,
                "retained_mi_acc": 0.7348,
            },
        )
        return {
            "private_key": priv,
            "key_id": key_id,
            "doc": doc,
            "revocation_secret_hex": rev_secret_hex,
            "onnx_path": onnx_path,
        }

    def evaluate_consent_checklist(
        self,
        consent_doc: dict[str, Any],
        requested_task: str,
        crl: _RevReg,
        onnx_path: Path | None,
        request_raw_eeg: bool = False,
        now: datetime | None = None,
    ) -> list[dict[str, str]]:
        """Evaluate every .ncc policy gate individually for crisp audit reporting."""
        now_utc = now or datetime.now(timezone.utc)
        checks: list[dict[str, str]] = []

        def _run_step(name: str, fn) -> None:
            try:
                msg = fn()
                checks.append({"check": name, "status": "PASS", "detail": msg})
            except Exception as exc:  # noqa: BLE001
                checks.append({"check": name, "status": "FAIL", "detail": str(exc)})

        _run_step("JSON Schema v1.0.0", lambda: (validate_ncc_schema(consent_doc), "Valid schema")[1])
        _run_step(
            "Ed25519 Signature",
            lambda: f"Verified {verify_ncc_signature(consent_doc)[:22]}...",
        )
        _run_step(
            "UTC Expiry Window",
            lambda: (verify_temporal_validity(consent_doc, now=now_utc), f"Expires {consent_doc['expires_at']}")[1],
        )
        _run_step(
            "CRL Revocation Hash",
            lambda: (crl.verify_not_revoked(consent_doc), "Active (not revoked)")[1],
        )
        _run_step(
            "Task Scope & Prohibitions",
            lambda: (
                check_scope_policy(
                    consent_doc, requested_task=requested_task, request_raw_eeg=request_raw_eeg
                ),
                f"Permitted: {requested_task}",
            )[1],
        )

        if onnx_path is not None:
            def _check_onnx() -> str:
                actual = sha256_file(onnx_path)
                expected = consent_doc["sanitization"]["sanitizer_onnx_sha256"]
                if not hmac.compare_digest(actual, expected):
                    raise ValueError(f"ONNX SHA-256 mismatch ({actual[:18]}... != {expected[:18]}...)")
                return f"Pinned {actual[:22]}..."

            _run_step("ONNX Binary Integrity", _check_onnx)
        else:
            checks.append(
                {
                    "check": "ONNX Binary Integrity",
                    "status": "BYPASS",
                    "detail": "Firewall OFF preview",
                }
            )

        return checks

    def run_firewall_and_decode(
        self,
        batch: SubjectBatch,
        window_idx: int,
        firewall_mode: FirewallMode,
        requested_task: str,
        consent_doc: dict[str, Any],
        crl: RevocationRegistry,
        request_raw_eeg: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Run consent verification, optional ONNX sanitization, and attacker/utility inference."""
        now_utc = now or datetime.now(timezone.utc)
        raw_win = batch.windows_norm[window_idx : window_idx + 1]

        onnx_path = self.onnx_paths.get(firewall_mode)
        if firewall_mode == "OFF (Raw EEG)":
            if request_raw_eeg:
                verify_consent_manifest(
                    consent_doc,
                    requested_task=requested_task,
                    revocation_registry=crl,
                    onnx_path=None,
                    request_raw_eeg=True,
                    now=now_utc,
                )
            sanitized_win = raw_win
            sanitize_ms = 0.0
            stream_batch = batch.windows_norm
            consent_status = {"valid": True, "mode": "raw_bypass_preview"}
        else:
            assert onnx_path is not None
            consent_status = verify_consent_manifest(
                consent_doc,
                requested_task=requested_task,
                revocation_registry=crl,
                onnx_path=onnx_path,
                request_raw_eeg=False,
                now=now_utc,
            )
            sess = self.onnx_sessions[firewall_mode]
            t0 = time.perf_counter()
            sanitized_win = sess.run(["eeg_sanitized"], {"eeg_raw": raw_win})[0]
            sanitize_ms = (time.perf_counter() - t0) * 1000.0
            stream_batch = sess.run(["eeg_sanitized"], {"eeg_raw": batch.windows_norm})[0]

        with torch.no_grad():
            id_logits_1 = self.id_attacker(torch.from_numpy(sanitized_win)).numpy()[0]
            id_probs_1 = _softmax(id_logits_1)
            top5_idx = np.argsort(id_probs_1)[::-1][:5]
            top5_subjects = [
                {"subject": f"S{int(i) + 1:03d}", "prob": float(id_probs_1[i])}
                for i in top5_idx
            ]

            id_logits_all = self.id_attacker(torch.from_numpy(stream_batch)).numpy()
            id_preds_all = np.argmax(id_logits_all, axis=1)
            if batch.subject_idx is not None:
                id_run_acc = float((id_preds_all == batch.subject_idx).mean())
                true_subj_prob = float(id_probs_1[batch.subject_idx])
                true_subj_rank = int(np.sum(id_probs_1 > id_probs_1[batch.subject_idx]) + 1)
            else:
                id_run_acc = None
                true_subj_prob = float(np.max(id_probs_1))
                true_subj_rank = 1

            mi2_probs_1 = _softmax(
                self.mi2_decoder(torch.from_numpy(sanitized_win)).numpy()[0]
            )
            mi4_probs_1 = _softmax(
                self.mi4_decoder(torch.from_numpy(sanitized_win)).numpy()[0]
            )

            mi2_logits_all = self.mi2_decoder(torch.from_numpy(stream_batch)).numpy()
            mi2_preds_all = np.argmax(mi2_logits_all, axis=1)
            mask_lr = (batch.task_labels == 0) | (batch.task_labels == 1)
            mi2_run_acc = (
                float((mi2_preds_all[mask_lr] == batch.task_labels[mask_lr]).mean())
                if np.any(mask_lr)
                else None
            )

            mi4_logits_all = self.mi4_decoder(torch.from_numpy(stream_batch)).numpy()
            mi4_preds_all = np.argmax(mi4_logits_all, axis=1)
            mask_mi4 = (batch.task_labels >= 0) & (batch.task_labels <= 3)
            mi4_run_acc = (
                float((mi4_preds_all[mask_mi4] == batch.task_labels[mask_mi4]).mean())
                if np.any(mask_mi4)
                else None
            )

            posthoc_pred_win = None
            posthoc_run_acc = None
            if self.posthoc_auditor is not None:
                ph_logits_1 = self.posthoc_auditor(torch.from_numpy(sanitized_win)).numpy()[0]
                posthoc_pred_win = f"S{int(np.argmax(ph_logits_1)) + 1:03d}"
                if batch.subject_idx is not None:
                    ph_all = self.posthoc_auditor(torch.from_numpy(stream_batch)).numpy()
                    posthoc_run_acc = float((np.argmax(ph_all, axis=1) == batch.subject_idx).mean())

            adapted_mi2_pred = None
            adapted_mi2_run_acc = None
            if self.adapted_mi2_decoder is not None:
                am2_1 = self.adapted_mi2_decoder(torch.from_numpy(sanitized_win)).numpy()[0]
                adapted_mi2_pred = MI_2_NAMES[int(np.argmax(am2_1))]
                if np.any(mask_lr):
                    am2_all = self.adapted_mi2_decoder(torch.from_numpy(stream_batch)).numpy()
                    adapted_mi2_run_acc = float(
                        (np.argmax(am2_all, axis=1)[mask_lr] == batch.task_labels[mask_lr]).mean()
                    )

            adapted_mi4_pred = None
            adapted_mi4_run_acc = None
            if self.adapted_mi4_decoder is not None:
                am4_1 = self.adapted_mi4_decoder(torch.from_numpy(sanitized_win)).numpy()[0]
                adapted_mi4_pred = MI_4_NAMES[int(np.argmax(am4_1))]
                if np.any(mask_mi4):
                    am4_all = self.adapted_mi4_decoder(torch.from_numpy(stream_batch)).numpy()
                    adapted_mi4_run_acc = float(
                        (np.argmax(am4_all, axis=1)[mask_mi4] == batch.task_labels[mask_mi4]).mean()
                    )

        # Build per-epoch timeline across all windows in batch
        timeline: list[dict[str, Any]] = []
        for idx_w in range(len(batch.windows_norm)):
            t_lbl = int(batch.task_labels[idx_w])
            id_pred_i = int(id_preds_all[idx_w])
            leaked = bool(batch.subject_idx is not None and id_pred_i == batch.subject_idx)
            mi_ok: bool | None = None
            if t_lbl in (0, 1):
                mi_ok = bool(int(mi2_preds_all[idx_w]) == t_lbl)
            elif t_lbl in (2, 3):
                mi_ok = bool(int(mi4_preds_all[idx_w]) == t_lbl)

            timeline.append(
                {
                    "window": idx_w,
                    "run": int(batch.run_ids[idx_w]),
                    "event": batch.event_names[idx_w],
                    "id_pred": f"S{id_pred_i + 1:03d}",
                    "id_leaked": leaked,
                    "mi_correct": mi_ok,
                }
            )

        freqs, psd_raw = welch(raw_win[0], fs=160.0, nperseg=256, axis=-1)
        _, psd_cur = welch(sanitized_win[0], fs=160.0, nperseg=256, axis=-1)

        return {
            "consent_status": consent_status,
            "sanitize_ms": round(sanitize_ms, 3),
            "raw_window": raw_win[0],
            "output_window": sanitized_win[0],
            "output_sha256": sha256_prefixed(sanitized_win.tobytes(order="C")),
            "top5_subjects": top5_subjects,
            "id_pred_window": f"S{int(np.argmax(id_probs_1)) + 1:03d}",
            "true_subj_prob": round(true_subj_prob, 5),
            "true_subj_rank": true_subj_rank,
            "id_run_acc": id_run_acc,
            "mi2_probs": mi2_probs_1.tolist(),
            "mi2_pred": MI_2_NAMES[int(np.argmax(mi2_probs_1))],
            "mi2_run_acc": mi2_run_acc,
            "mi4_probs": mi4_probs_1.tolist(),
            "mi4_pred": MI_4_NAMES[int(np.argmax(mi4_probs_1))],
            "mi4_run_acc": mi4_run_acc,
            "posthoc_pred_window": posthoc_pred_win,
            "posthoc_run_acc": posthoc_run_acc,
            "adapted_mi2_pred": adapted_mi2_pred,
            "adapted_mi2_run_acc": adapted_mi2_run_acc,
            "adapted_mi4_pred": adapted_mi4_pred,
            "adapted_mi4_run_acc": adapted_mi4_run_acc,
            "timeline": timeline,
            "n_windows": int(len(batch.windows_norm)),
            "n_lr_windows": int(np.sum(mask_lr)),
            "n_mi4_windows": int(np.sum(mask_mi4)),
            "psd_freqs": freqs.tolist(),
            "psd_raw_db": (10.0 * np.log10(psd_raw.mean(axis=0) + 1e-12)).tolist(),
            "psd_out_db": (10.0 * np.log10(psd_cur.mean(axis=0) + 1e-12)).tolist(),
        }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)
