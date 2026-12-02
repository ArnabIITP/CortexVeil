"""Generate Markdown summary comparing raw baseline vs FP32/INT8 ONNX sanitized EEG."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import REPORTS_DIR


def main() -> None:
    base = json.loads(
        (REPORTS_DIR / "baseline_leakage_benchmark_channel_zscore.json").read_text(encoding="utf-8")
    )["benchmarks"]
    ev = json.loads(
        (REPORTS_DIR / "sanitizer_full_evaluation.json").read_text(encoding="utf-8")
    )
    onnx_b = ev["onnx_benchmark"]
    frz = ev["frozen_models_on_sanitized"]
    adp = ev["adaptive_models_on_sanitized"]
    psd = ev["spectral_bandpower_shift"]

    lines = [
        "# SignalSanitizer: Adversarial + Spectral/Spatial EEG Sanitization & ONNX Benchmark",
        "",
        "## 1. ONNX Export, Parity & CPU Latency (`(1, 64, 640)` window, 300 iterations)",
        "",
        f"- **FP32 ONNX**: `{onnx_b['fp32_onnx_path'].replace(chr(92), '/')}` ({onnx_b['fp32_size_kb']} KB)",
        f"- **INT8 ONNX (`QOperator` dense Conv INT8 + FP32 grouped FIR)**: `{onnx_b['int8_onnx_path'].replace(chr(92), '/')}` ({onnx_b['int8_size_kb']} KB)",
        f"- **Parity (FP32 vs PyTorch)**: Cosine Sim = `{onnx_b['parity']['fp32_vs_pytorch']['mean_cosine_sim']}`, RMSE = `{onnx_b['parity']['fp32_vs_pytorch']['rmse']}`",
        f"- **Parity (INT8 vs PyTorch)**: Cosine Sim = `{onnx_b['parity']['int8_vs_pytorch']['mean_cosine_sim']}`, RMSE = `{onnx_b['parity']['int8_vs_pytorch']['rmse']}`",
        "",
        "| Backend | Threads | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | < 20 ms p99 |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for label, rows in [
        ("FP32 ONNX", onnx_b["cpu_latency_fp32"]),
        ("INT8 ONNX", onnx_b["cpu_latency_int8"]),
    ]:
        for r in rows:
            ok = "PASS" if r["under_20ms_p99"] else "FAIL"
            lines.append(
                f"| {label} | {r['intra_threads']} | {r['mean_ms']:.3f} | {r['p50_ms']:.3f} | "
                f"{r['p95_ms']:.3f} | {r['p99_ms']:.3f} | {ok} |"
            )

    lines += [
        "",
        "## 2. Biometric Privacy Leakage vs. Motor-Imagery Utility (Unseen Test Runs 12, 14)",
        "",
        "| Benchmark | Chance | Raw Baseline | PyTorch Sanitized | FP32 ONNX (Frozen) | INT8 ONNX (Frozen) | Adaptive / Retrained (30 ep) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `subject_id_all_to_mi` (109 subj) | 0.92% | **{base['subject_id_all_to_mi']['test_top1_acc']:.2%}** | "
        f"{frz['pytorch_fp32']['subject_id_all_to_mi']['top1_acc']:.2%} | "
        f"{frz['onnx_fp32']['subject_id_all_to_mi']['top1_acc']:.2%} | "
        f"{frz['onnx_int8']['subject_id_all_to_mi']['top1_acc']:.2%} | "
        f"**{adp['adaptive_subject_id_all_to_mi']['test_top1_acc']:.2%}** (median {adp['adaptive_subject_id_all_to_mi']['per_subject_summary']['median']:.2%}) |",
        f"| `subject_id_mi_only` (109 subj) | 0.92% | **{base['subject_id_mi_only']['test_top1_acc']:.2%}** | "
        f"{frz['pytorch_fp32']['subject_id_mi_only']['top1_acc']:.2%} | "
        f"{frz['onnx_fp32']['subject_id_mi_only']['top1_acc']:.2%} | "
        f"{frz['onnx_int8']['subject_id_mi_only']['top1_acc']:.2%} | N/A |",
        f"| `mi_2class_run_disjoint` (L vs R) | 50.00% | **{base['mi_2class_run_disjoint']['test_top1_acc']:.2%}** | "
        f"{frz['pytorch_fp32']['mi_2class_run_disjoint']['top1_acc']:.2%} | "
        f"{frz['onnx_fp32']['mi_2class_run_disjoint']['top1_acc']:.2%} | "
        f"{frz['onnx_int8']['mi_2class_run_disjoint']['top1_acc']:.2%} | "
        f"**{adp['adapted_mi_2class_run_disjoint']['test_top1_acc']:.2%}** |",
        f"| `mi_4class_run_disjoint` (L/R/Fists/Feet) | 25.00% | **{base['mi_4class_run_disjoint']['test_top1_acc']:.2%}** | "
        f"{frz['pytorch_fp32']['mi_4class_run_disjoint']['top1_acc']:.2%} | "
        f"{frz['onnx_fp32']['mi_4class_run_disjoint']['top1_acc']:.2%} | "
        f"{frz['onnx_int8']['mi_4class_run_disjoint']['top1_acc']:.2%} | "
        f"**{adp['adapted_mi_4class_run_disjoint']['test_top1_acc']:.2%}** |",
        f"| `mi_2class_cross_subject` (11 subj) | 50.00% | **{base['mi_2class_cross_subject']['test_top1_acc']:.2%}** | "
        f"{frz['pytorch_fp32']['mi_2class_cross_subject']['top1_acc']:.2%} | "
        f"{frz['onnx_fp32']['mi_2class_cross_subject']['top1_acc']:.2%} | "
        f"{frz['onnx_int8']['mi_2class_cross_subject']['top1_acc']:.2%} | N/A |",
        f"| `mi_4class_cross_subject` (11 subj) | 25.00% | **{base['mi_4class_cross_subject']['test_top1_acc']:.2%}** | "
        f"{frz['pytorch_fp32']['mi_4class_cross_subject']['top1_acc']:.2%} | "
        f"{frz['onnx_fp32']['mi_4class_cross_subject']['top1_acc']:.2%} | "
        f"{frz['onnx_int8']['mi_4class_cross_subject']['top1_acc']:.2%} | N/A |",
        "",
        "## 3. Welch PSD Spectral Bandpower Shift (Raw vs. Sanitized)",
        "",
        "| Band | Raw Power | Sanitized Power | Change (dB) |",
        "|---|---:|---:|---:|",
    ]
    for band, vals in psd.items():
        lines.append(
            f"| `{band}` | {vals['raw_power']:.6f} | {vals['sanitized_power']:.6f} | {vals['change_db']:+.2f} dB |"
        )

    out_md = REPORTS_DIR / "sanitizer_benchmark_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
