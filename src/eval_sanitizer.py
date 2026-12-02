"""Rigorous evaluation of SignalSanitizer (PyTorch, FP32 ONNX, INT8 ONNX) against frozen
and freshly retrained adaptive Subject-ID attackers and Motor-Imagery utility decoders.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import welch
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.config import CHECKPOINTS_DIR, OUTPUTS_DIR, PROCESSED_DIR, REPORTS_DIR, ensure_dirs
from src.dataset import EEGBCIMemmapStore, SplitIndices, build_split
from src.export_onnx import (
    export_and_benchmark,
    load_sanitizer_from_checkpoint,
    make_cpu_session,
)
from src.models.eegnet import EEGNet
from src.models.sanitizer import SignalSanitizer
from src.train_sanitizer import load_pretrained_eegnet
from src.trainer import ShardedSplitCache, compute_per_subject_stats, set_seed


def _eval_classifier_on_sanitized(
    sanitizer_fn,
    classifier: EEGNet,
    store: EEGBCIMemmapStore,
    split: SplitIndices,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Evaluate a frozen EEGNet classifier on sanitized test windows."""
    classifier.eval()
    target_all = store.meta[split.target_key]
    y_test = target_all[split.test_idx].astype(np.int64)
    subj_test = store.meta["subject_id"][split.test_idx].astype(np.int64)

    all_logits: list[np.ndarray] = []
    for s in range(0, len(split.test_idx), batch_size):
        sel = split.test_idx[s : s + batch_size]
        x_np = store.get_normalized_batch(sel, norm="channel_zscore")
        x_san_np = sanitizer_fn(x_np)
        with torch.no_grad():
            logits = classifier(torch.from_numpy(x_san_np).to(device))
            all_logits.append(logits.cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    preds = np.argmax(logits_np, axis=1)
    top1 = float((preds == y_test).mean())
    bal = float(balanced_accuracy_score(y_test, preds))
    mf1 = float(f1_score(y_test, preds, average="macro", zero_division=0))

    res: dict[str, Any] = {
        "n_samples": int(len(y_test)),
        "chance_acc": round(split.chance_acc, 6),
        "top1_acc": round(top1, 5),
        "balanced_acc": round(bal, 5),
        "macro_f1": round(mf1, 5),
    }
    if split.n_classes >= 5:
        top5_preds = np.argsort(logits_np, axis=1)[:, -5:]
        top5 = float(np.mean([y_test[i] in top5_preds[i] for i in range(len(y_test))]))
        res["top5_acc"] = round(top5, 5)
        res["per_subject_summary"] = {
            k: v
            for k, v in compute_per_subject_stats(y_test, preds, subj_test).items()
            if k != "per_subject_acc"
        }
    return res


def _build_sanitized_memmap(
    sanitizer: SignalSanitizer,
    store: EEGBCIMemmapStore,
    out_dir: Path,
    device: torch.device,
    batch_size: int = 256,
) -> EEGBCIMemmapStore:
    """Apply frozen SignalSanitizer to all windows and store temporary sanitized memmap."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_path = out_dir / "signals.dat"
    sanitizer.eval()

    n = store.n_windows
    with open(sig_path, "wb") as f, torch.no_grad():
        for lo in range(0, n, batch_size):
            hi = min(lo + batch_size, n)
            idx = np.arange(lo, hi, dtype=np.int64)
            x_np = store.get_normalized_batch(idx, norm="channel_zscore")
            x_san = sanitizer(torch.from_numpy(x_np).to(device)).cpu().numpy().astype(np.float32)
            f.write(x_san.tobytes(order="C"))

    shutil.copy2(store.processed_dir / "metadata.npz", out_dir / "metadata.npz")
    summary = dict(store.summary)
    summary["memmap_path"] = str(sig_path)
    (out_dir / "preprocess_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return EEGBCIMemmapStore(processed_dir=out_dir)


def _train_adaptive_eegnet(
    san_store: EEGBCIMemmapStore,
    split: SplitIndices,
    device: torch.device,
    F1: int = 16,
    D: int = 2,
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    dropout: float = 0.2,
    linear_max_norm: float | None = None,
    patience: int = 10,
    seed: int = 123,
    save_ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Train a fresh EEGNet from scratch on sanitized signals (adaptive attacker or adapted decoder)."""
    set_seed(seed)
    model = EEGNet(
        n_channels=san_store.n_channels,
        n_samples=san_store.n_samples,
        n_classes=split.n_classes,
        F1=F1,
        D=D,
        F2=F1 * D,
        dropout_rate=dropout,
        spatial_max_norm=1.0,
        linear_max_norm=linear_max_norm,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    crit = nn.CrossEntropyLoss()

    cache_dir = san_store.processed_dir / f"_tmp_adapt_{split.name}"
    cache = ShardedSplitCache(san_store, split, norm="none", cache_dir=cache_dir, seed=seed)

    best_val = -1.0
    best_state = None
    best_ep = 0
    stale = 0

    try:
        for ep in range(1, epochs + 1):
            model.train()
            for x_b, y_b in cache.iter_train_batches(batch_size=batch_size):
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, dtype=torch.long, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(x_b), y_b)
                loss.backward()
                opt.step()
                model.apply_constraints_()
            sched.step()

            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for x_b, y_b in cache.iter_eval_batches("val", batch_size=batch_size):
                    x_b = x_b.to(device, non_blocking=True)
                    y_b = y_b.to(device, dtype=torch.long, non_blocking=True)
                    val_correct += int((model(x_b).argmax(dim=1) == y_b).sum().item())
                    val_total += int(y_b.size(0))
            val_acc = val_correct / max(val_total, 1)

            if val_acc > best_val:
                best_val = val_acc
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1

            if ep == 1 or ep % 5 == 0 or stale == 0:
                print(
                    f"  [adaptive {split.name}] ep {ep:02d}/{epochs} | val_acc={val_acc:.2%}",
                    flush=True,
                )
            if stale >= patience:
                break

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            if save_ckpt_path is not None:
                save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": best_state,
                        "config": {
                            "F1": F1,
                            "D": D,
                            "F2": F1 * D,
                            "kern_length": 79,
                            "sep_kern_length": 15,
                            "pool1": 4,
                            "pool2": 8,
                            "dropout_rate": dropout,
                            "spatial_max_norm": 1.0,
                            "linear_max_norm": linear_max_norm,
                        },
                        "n_channels": san_store.n_channels,
                        "n_samples": san_store.n_samples,
                        "n_classes": split.n_classes,
                        "best_epoch": best_ep,
                        "best_val_acc": best_val,
                    },
                    save_ckpt_path,
                )

        model.eval()
        all_logits: list[np.ndarray] = []
        with torch.no_grad():
            for x_b, _ in cache.iter_eval_batches("test", batch_size=batch_size):
                all_logits.append(model(x_b.to(device)).cpu().numpy())
        logits_np = np.concatenate(all_logits, axis=0)
        preds = np.argmax(logits_np, axis=1)
        y_test = cache.test_labels

        top1 = float((preds == y_test).mean())
        bal = float(balanced_accuracy_score(y_test, preds))
        mf1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        res: dict[str, Any] = {
            "best_epoch": best_ep,
            "val_top1_acc": round(best_val, 5),
            "test_top1_acc": round(top1, 5),
            "test_balanced_acc": round(bal, 5),
            "test_macro_f1": round(mf1, 5),
            "chance_acc": round(split.chance_acc, 6),
        }
        if split.n_classes >= 5:
            top5_preds = np.argsort(logits_np, axis=1)[:, -5:]
            res["test_top5_acc"] = round(
                float(np.mean([y_test[i] in top5_preds[i] for i in range(len(y_test))])),
                5,
            )
            res["per_subject_summary"] = {
                k: v
                for k, v in compute_per_subject_stats(y_test, preds, cache.test_subjects).items()
                if k != "per_subject_acc"
            }
        return res
    finally:
        cache.cleanup()


def compute_bandpower_shift(
    sanitizer: SignalSanitizer,
    store: EEGBCIMemmapStore,
    test_idx: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Compare raw vs sanitized Welch PSD bandpowers across EEG bands."""
    sel = test_idx[:512]
    x_raw = store.get_normalized_batch(sel, norm="channel_zscore")
    with torch.no_grad():
        x_san = sanitizer(torch.from_numpy(x_raw).to(device)).cpu().numpy()

    freqs, psd_raw = welch(x_raw, fs=160.0, nperseg=256, axis=-1)
    _, psd_san = welch(x_san, fs=160.0, nperseg=256, axis=-1)
    mean_raw = psd_raw.mean(axis=(0, 1))
    mean_san = psd_san.mean(axis=(0, 1))

    bands = {
        "delta_theta_1_7.5Hz": (1.0, 7.5),
        "mu_7.5_13.5Hz": (7.5, 13.5),
        "beta_13.5_31Hz": (13.5, 31.0),
        "gamma_emg_31_50Hz": (31.0, 50.0),
    }
    stats: dict[str, Any] = {}
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        p_r = float(np.trapezoid(mean_raw[mask], freqs[mask]))
        p_s = float(np.trapezoid(mean_san[mask], freqs[mask]))
        ratio_db = 10.0 * float(np.log10((p_s + 1e-12) / (p_r + 1e-12)))
        stats[name] = {
            "raw_power": round(p_r, 6),
            "sanitized_power": round(p_s, 6),
            "change_db": round(ratio_db, 2),
        }
    return stats


def evaluate_all(
    ckpt_path: Path = CHECKPOINTS_DIR / "signal_sanitizer.pt",
    run_adaptive: bool = True,
    adaptive_epochs: int = 35,
) -> dict[str, Any]:
    """Run full ONNX export + latency + frozen & adaptive evaluation."""
    t0 = time.time()
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Export FP32 & INT8 ONNX and benchmark CPU latency
    onnx_report = export_and_benchmark(ckpt_path=ckpt_path, dry_run=False)

    sanitizer, ckpt_meta = load_sanitizer_from_checkpoint(ckpt_path)
    sanitizer = sanitizer.to(device).eval()

    sess_fp32 = make_cpu_session(Path(onnx_report["fp32_onnx_path"]), intra_threads=8)
    sess_int8 = make_cpu_session(Path(onnx_report["int8_onnx_path"]), intra_threads=8)

    def _pt_fn(x_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return sanitizer(torch.from_numpy(x_np).to(device)).cpu().numpy()

    def _fp32_onnx_fn(x_np: np.ndarray) -> np.ndarray:
        return sess_fp32.run(["eeg_sanitized"], {"eeg_raw": x_np.astype(np.float32, copy=False)})[0]

    def _int8_onnx_fn(x_np: np.ndarray) -> np.ndarray:
        return sess_int8.run(["eeg_sanitized"], {"eeg_raw": x_np.astype(np.float32, copy=False)})[0]

    store = EEGBCIMemmapStore()
    sp_id = build_split(store, "subject_id_all_to_mi")
    sp_m2 = build_split(store, "mi_2class_run_disjoint")
    sp_m4 = build_split(store, "mi_4class_run_disjoint")
    sp_m2_cs = build_split(store, "mi_2class_cross_subject")
    sp_m4_cs = build_split(store, "mi_4class_cross_subject")

    a_frozen = load_pretrained_eegnet(
        CHECKPOINTS_DIR / "eegnet_subject_id_all_to_mi_channel_zscore.pt", device
    )
    a_frozen_mi = load_pretrained_eegnet(
        CHECKPOINTS_DIR / "eegnet_subject_id_mi_only_channel_zscore.pt", device
    )
    m_m2 = load_pretrained_eegnet(
        CHECKPOINTS_DIR / "eegnet_mi_2class_run_disjoint_channel_zscore.pt", device
    )
    m_m4 = load_pretrained_eegnet(
        CHECKPOINTS_DIR / "eegnet_mi_4class_run_disjoint_channel_zscore.pt", device
    )
    m_m2_cs = load_pretrained_eegnet(
        CHECKPOINTS_DIR / "eegnet_mi_2class_cross_subject_channel_zscore.pt", device
    )
    m_m4_cs = load_pretrained_eegnet(
        CHECKPOINTS_DIR / "eegnet_mi_4class_cross_subject_channel_zscore.pt", device
    )

    frozen_eval: dict[str, Any] = {}
    for backend_name, fn in [
        ("pytorch_fp32", _pt_fn),
        ("onnx_fp32", _fp32_onnx_fn),
        ("onnx_int8", _int8_onnx_fn),
    ]:
        print(f"[eval] Evaluating frozen models under {backend_name}...", flush=True)
        frozen_eval[backend_name] = {
            "subject_id_all_to_mi": _eval_classifier_on_sanitized(fn, a_frozen, store, sp_id, device),
            "subject_id_mi_only": _eval_classifier_on_sanitized(fn, a_frozen_mi, store, sp_id, device),
            "mi_2class_run_disjoint": _eval_classifier_on_sanitized(fn, m_m2, store, sp_m2, device),
            "mi_4class_run_disjoint": _eval_classifier_on_sanitized(fn, m_m4, store, sp_m4, device),
            "mi_2class_cross_subject": _eval_classifier_on_sanitized(fn, m_m2_cs, store, sp_m2_cs, device),
            "mi_4class_cross_subject": _eval_classifier_on_sanitized(fn, m_m4_cs, store, sp_m4_cs, device),
        }

    psd_shift = compute_bandpower_shift(sanitizer, store, sp_id.test_idx, device)

    adaptive_eval: dict[str, Any] = {}
    if run_adaptive:
        print("[eval] Materializing sanitized memmap for adaptive retrained evaluation...", flush=True)
        tmp_san_dir = PROCESSED_DIR / "_tmp_sanitized_eval"
        try:
            san_store = _build_sanitized_memmap(sanitizer, store, tmp_san_dir, device)
            adaptive_eval["adaptive_subject_id_all_to_mi"] = _train_adaptive_eegnet(
                san_store,
                sp_id,
                device,
                F1=16,
                D=2,
                epochs=adaptive_epochs,
                batch_size=128,
                lr=1.5e-3,
                dropout=0.2,
                linear_max_norm=None,
                patience=10,
                save_ckpt_path=CHECKPOINTS_DIR / "eegnet_posthoc_auditor.pt",
            )
            adaptive_eval["adapted_mi_2class_run_disjoint"] = _train_adaptive_eegnet(
                san_store,
                sp_m2,
                device,
                F1=8,
                D=2,
                epochs=adaptive_epochs,
                batch_size=64,
                lr=1e-3,
                dropout=0.3,
                linear_max_norm=0.5,
                patience=12,
                save_ckpt_path=CHECKPOINTS_DIR / "eegnet_adapted_mi2.pt",
            )
            adaptive_eval["adapted_mi_4class_run_disjoint"] = _train_adaptive_eegnet(
                san_store,
                sp_m4,
                device,
                F1=8,
                D=2,
                epochs=adaptive_epochs,
                batch_size=64,
                lr=1e-3,
                dropout=0.3,
                linear_max_norm=0.5,
                patience=12,
                save_ckpt_path=CHECKPOINTS_DIR / "eegnet_adapted_mi4.pt",
            )
        finally:
            if "san_store" in locals() and getattr(san_store, "signals", None) is not None:
                mm = getattr(san_store.signals, "_mmap", None)
                if mm is not None:
                    mm.close()
                del san_store
            if tmp_san_dir.exists():
                shutil.rmtree(tmp_san_dir, ignore_errors=True)

    full_report = {
        "sanitizer_checkpoint": str(ckpt_path),
        "best_epoch": ckpt_meta["best_epoch"],
        "onnx_benchmark": onnx_report,
        "spectral_bandpower_shift": psd_shift,
        "frozen_models_on_sanitized": frozen_eval,
        "adaptive_models_on_sanitized": adaptive_eval,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json = REPORTS_DIR / "sanitizer_full_evaluation.json"
    out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"[eval] Saved full evaluation report -> {out_json}", flush=True)
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained SignalSanitizer and ONNX artifacts")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS_DIR / "signal_sanitizer.pt")
    parser.add_argument("--skip-adaptive", action="store_true")
    parser.add_argument("--adaptive-epochs", type=int, default=35)
    args = parser.parse_args()

    evaluate_all(
        ckpt_path=args.checkpoint,
        run_adaptive=not args.skip_adaptive,
        adaptive_epochs=args.adaptive_epochs,
    )


if __name__ == "__main__":
    main()
