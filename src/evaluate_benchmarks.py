"""Aggregate Subject-ID leakage and Motor-Imagery utility benchmarks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import CHECKPOINTS_DIR, PROCESSED_DIR, REPORTS_DIR, ensure_dirs
from src.models.eegnet import EEGNet


def measure_inference_latency(
    checkpoint_path: Path,
    n_warmup: int = 20,
    n_iters: int = 200,
) -> dict[str, float]:
    """Measure single-window forward-pass latency (ms) on CPU and GPU if available."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = EEGNet(
        n_channels=int(ckpt["n_channels"]),
        n_samples=int(ckpt["n_samples"]),
        n_classes=int(ckpt["n_classes"]),
        F1=int(cfg["F1"]),
        D=int(cfg["D"]),
        F2=int(cfg["F2"]),
        kern_length=int(cfg["kern_length"]),
        sep_kern_length=int(cfg["sep_kern_length"]),
        pool1=int(cfg["pool1"]),
        pool2=int(cfg["pool2"]),
        dropout_rate=float(cfg["dropout_rate"]),
        spatial_max_norm=cfg["spatial_max_norm"],
        linear_max_norm=cfg["linear_max_norm"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x_cpu = torch.randn(1, int(ckpt["n_channels"]), int(ckpt["n_samples"]))
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x_cpu)
        cpu_times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _ = model(x_cpu)
            cpu_times.append((time.perf_counter() - t0) * 1000.0)

    out: dict[str, float] = {
        "cpu_mean_ms": round(float(np.mean(cpu_times)), 3),
        "cpu_p95_ms": round(float(np.percentile(cpu_times, 95)), 3),
    }

    if torch.cuda.is_available():
        device = torch.device("cuda")
        model = model.to(device)
        x_gpu = x_cpu.to(device)
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(x_gpu)
            torch.cuda.synchronize()
            gpu_times = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                _ = model(x_gpu)
                torch.cuda.synchronize()
                gpu_times.append((time.perf_counter() - t0) * 1000.0)
        out["gpu_mean_ms"] = round(float(np.mean(gpu_times)), 3)
        out["gpu_p95_ms"] = round(float(np.percentile(gpu_times, 95)), 3)

    return out


def aggregate_reports(norm: str = "channel_zscore") -> dict[str, Any]:
    """Collect all trained benchmark JSONs, measure latency, and emit summary reports."""
    ensure_dirs()
    ingest_summary = json.loads((PROCESSED_DIR / "ingest_manifest.json").read_text(encoding="utf-8"))
    prep_summary = json.loads((PROCESSED_DIR / "preprocess_summary.json").read_text(encoding="utf-8"))

    tasks = [
        "subject_id_all_to_mi",
        "subject_id_mi_only",
        "mi_2class_run_disjoint",
        "mi_2class_cross_subject",
        "mi_4class_run_disjoint",
        "mi_4class_cross_subject",
    ]

    benchmarks: dict[str, Any] = {}
    for task in tasks:
        rep_file = REPORTS_DIR / f"metrics_{task}_{norm}.json"
        ckpt_file = CHECKPOINTS_DIR / f"eegnet_{task}_{norm}.pt"
        if not rep_file.is_file():
            continue
        data = json.loads(rep_file.read_text(encoding="utf-8"))
        latency = measure_inference_latency(ckpt_file) if ckpt_file.is_file() else {}
        test_m = data["test_metrics"]
        chance = float(data["chance_acc"])
        benchmarks[task] = {
            "n_classes": data["n_classes"],
            "chance_acc": chance,
            "n_params": data["n_params"],
            "split_sizes": data["split_sizes"],
            "best_epoch": data["best_epoch"],
            "val_top1_acc": data["val_metrics"]["top1_acc"],
            "test_top1_acc": test_m["top1_acc"],
            "test_balanced_acc": test_m["balanced_acc"],
            "test_macro_f1": test_m["macro_f1"],
            "test_top5_acc": test_m.get("top5_acc"),
            "leakage_ratio_vs_chance": round(test_m["top1_acc"] / max(chance, 1e-9), 2),
            "per_subject_summary": data["per_subject_summary"],
            "confusion_matrix": data.get("confusion_matrix"),
            "latency_ms": latency,
        }

    summary = {
        "dataset": {
            "name": "PhysioNet EEGMMIDB (mne.datasets.eegbci)",
            "n_subjects": ingest_summary["n_subjects"],
            "n_runs_per_subject": ingest_summary["n_runs_per_subject"],
            "n_edf_files": ingest_summary["n_files"],
            "raw_size_gb": ingest_summary["total_gb"],
            "sfreq_distribution": ingest_summary["sfreq_distribution"],
            "preprocessed_windows": prep_summary["n_windows"],
            "window_sec": prep_summary["window_sec"],
            "window_samples": prep_summary["window_samples"],
            "target_sfreq": prep_summary["target_sfreq"],
            "bandpass_hz": prep_summary["bandpass_hz"],
            "reference": prep_summary["reference"],
            "norm": norm,
        },
        "benchmarks": benchmarks,
    }

    out_json = REPORTS_DIR / f"baseline_leakage_benchmark_{norm}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# PhysioNet EEGMMIDB (109 Subjects) Baseline Leakage & Utility Benchmark",
        "",
        "## Dataset & Preprocessing",
        f"- **Subjects**: {summary['dataset']['n_subjects']} (`S001`–`S109`), {summary['dataset']['n_edf_files']} EDF files ({summary['dataset']['raw_size_gb']} GB)",
        f"- **Original Sampling Rates**: {summary['dataset']['sfreq_distribution']}",
        f"- **Preprocessed Cache**: {summary['dataset']['preprocessed_windows']:,} windows of `(64, {summary['dataset']['window_samples']})` ({summary['dataset']['window_sec']}s @ {summary['dataset']['target_sfreq']} Hz)",
        f"- **Filter & Norm**: {summary['dataset']['bandpass_hz']} Hz 4th-order Butterworth + CAR + `{norm}`",
        "",
        "## Benchmark Summary",
        "",
        "| Task | Classes | Chance | Train / Val / Test | Test Top-1 | Test Top-5 | Balanced Acc | Macro-F1 | Risk / Chance | CPU ms |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, b in benchmarks.items():
        sz = b["split_sizes"]
        top5_str = f"{b['test_top5_acc']:.2%}" if b["test_top5_acc"] is not None else "—"
        cpu_ms = b["latency_ms"].get("cpu_mean_ms", "—")
        md_lines.append(
            f"| `{task}` | {b['n_classes']} | {b['chance_acc']:.2%} | "
            f"{sz['train']:,} / {sz['val']:,} / {sz['test']:,} | "
            f"**{b['test_top1_acc']:.2%}** | {top5_str} | {b['test_balanced_acc']:.2%} | "
            f"{b['test_macro_f1']:.4f} | {b['leakage_ratio_vs_chance']}x | {cpu_ms} |"
        )

    out_md = REPORTS_DIR / f"baseline_leakage_benchmark_{norm}.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[eval] Saved {out_json} and {out_md}")
    return summary


def main() -> None:
    aggregate_reports()


if __name__ == "__main__":
    main()
