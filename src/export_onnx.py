"""Export SignalSanitizer to FP32 and INT8 ONNX, verify numerical parity, and benchmark CPU latency."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.config import CHECKPOINTS_DIR, OUTPUTS_DIR, REPORTS_DIR, ensure_dirs
from src.dataset import EEGBCIMemmapStore, build_split
from src.models.sanitizer import SignalSanitizer


class EEGCalibrationReader(CalibrationDataReader):
    """Feeds representative normalized EEG windows to ONNX Runtime static INT8 calibration."""

    def __init__(self, samples: np.ndarray, input_name: str = "eeg_raw") -> None:
        self.input_name = input_name
        self.samples = samples.astype(np.float32, copy=False)
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self.samples):
            return None
        batch = self.samples[self._idx : self._idx + 1]
        self._idx += 1
        return {self.input_name: batch}


def load_sanitizer_from_checkpoint(ckpt_path: Path) -> tuple[SignalSanitizer, dict[str, Any]]:
    """Instantiate SignalSanitizer and load trained weights on CPU."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["sanitizer_config"]
    model = SignalSanitizer(
        n_channels=int(cfg["n_channels"]),
        bottleneck_dim=int(cfg["bottleneck_dim"]),
        fir_taps=int(cfg["fir_taps"]),
        fs=float(cfg["fs"]),
        bands_hz=tuple(tuple(b) for b in cfg["bands_hz"]),
        freeze_fir=bool(cfg["freeze_fir"]),
        adv_blocks=int(cfg["adv_blocks"]),
        output_zscore=bool(cfg["output_zscore"]),
    )
    model.load_state_dict(ckpt["sanitizer_state_dict"])
    model.eval()
    return model, ckpt


def export_fp32_onnx(
    model: SignalSanitizer,
    fp32_path: Path,
    n_channels: int = 64,
    n_samples: int = 640,
    opset: int = 17,
) -> Path:
    """Export PyTorch SignalSanitizer to verified FP32 ONNX with dynamic batch axis."""
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.randn(1, n_channels, n_samples, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["eeg_raw"],
        output_names=["eeg_sanitized"],
        dynamic_axes={
            "eeg_raw": {0: "batch"},
            "eeg_sanitized": {0: "batch"},
        },
        dynamo=False,
    )
    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)
    return fp32_path


def _get_grouped_conv_names(onnx_path: Path) -> list[str]:
    """Return node names of grouped Conv ops (depthwise FIR/temporal) for FP32 retention."""
    model = onnx.load(str(onnx_path))
    excluded: list[str] = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        group_attr = next((a for a in node.attribute if a.name == "group"), None)
        if group_attr is not None and group_attr.i > 1 and node.name:
            excluded.append(node.name)
    return excluded


def quantize_int8_onnx(
    fp32_path: Path,
    int8_path: Path,
    calib_samples: np.ndarray,
    activation_type: QuantType = QuantType.QUInt8,
    weight_type: QuantType = QuantType.QInt8,
) -> Path:
    """Pre-process and statically quantize dense Conv layers (group=1) to INT8 QOperator ONNX."""
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    pre_path = int8_path.with_suffix(".pre.onnx")

    quant_pre_process(
        input_model_path=str(fp32_path),
        output_model_path=str(pre_path),
        skip_symbolic_shape=False,
    )
    grouped_convs = _get_grouped_conv_names(pre_path)
    reader = EEGCalibrationReader(calib_samples, input_name="eeg_raw")
    quantize_static(
        model_input=str(pre_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QOperator,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=grouped_convs,
        per_channel=False,
        reduce_range=False,
        activation_type=activation_type,
        weight_type=weight_type,
        calibrate_method=CalibrationMethod.MinMax,
    )
    if pre_path.exists():
        pre_path.unlink()

    onnx_model = onnx.load(str(int8_path))
    onnx.checker.check_model(onnx_model)
    return int8_path


def make_cpu_session(onnx_path: Path, intra_threads: int = 1) -> ort.InferenceSession:
    """Create ONNX Runtime CPU session with deterministic threading."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def benchmark_ort_latency(
    onnx_path: Path,
    sample: np.ndarray,
    intra_threads: int = 1,
    n_warmup: int = 30,
    n_iters: int = 300,
) -> dict[str, float]:
    """Benchmark single-window (1, 64, 640) ONNX Runtime CPU latency in milliseconds."""
    sess = make_cpu_session(onnx_path, intra_threads=intra_threads)
    feed = {"eeg_raw": sample[:1].astype(np.float32, copy=False)}

    for _ in range(n_warmup):
        _ = sess.run(["eeg_sanitized"], feed)

    times_ms = np.empty(n_iters, dtype=np.float64)
    for i in range(n_iters):
        t0 = time.perf_counter()
        _ = sess.run(["eeg_sanitized"], feed)
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    return {
        "intra_threads": int(intra_threads),
        "n_iters": int(n_iters),
        "mean_ms": round(float(times_ms.mean()), 4),
        "std_ms": round(float(times_ms.std()), 4),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(times_ms, 99)), 4),
        "min_ms": round(float(times_ms.min()), 4),
        "max_ms": round(float(times_ms.max()), 4),
        "under_20ms_p99": bool(np.percentile(times_ms, 99) < 20.0),
    }


@torch.no_grad()
def verify_onnx_parity(
    torch_model: SignalSanitizer,
    fp32_path: Path,
    int8_path: Path,
    eval_samples: np.ndarray,
) -> dict[str, Any]:
    """Compare PyTorch vs FP32 ONNX and INT8 ONNX numerical outputs on real EEG windows."""
    torch_model.eval()
    pt_out = torch_model(torch.from_numpy(eval_samples)).cpu().numpy()

    sess_fp32 = make_cpu_session(fp32_path, intra_threads=4)
    fp32_out = sess_fp32.run(["eeg_sanitized"], {"eeg_raw": eval_samples})[0]

    sess_int8 = make_cpu_session(int8_path, intra_threads=4)
    int8_out = sess_int8.run(["eeg_sanitized"], {"eeg_raw": eval_samples})[0]

    def _diff_metrics(ref: np.ndarray, test: np.ndarray) -> dict[str, float]:
        diff = ref - test
        mse = float(np.mean(diff**2))
        max_abs = float(np.max(np.abs(diff)))
        ref_flat = ref.reshape(len(ref), -1)
        test_flat = test.reshape(len(test), -1)
        num = np.sum(ref_flat * test_flat, axis=1)
        den = np.linalg.norm(ref_flat, axis=1) * np.linalg.norm(test_flat, axis=1) + 1e-8
        cos = float(np.mean(num / den))
        return {
            "mse": round(mse, 7),
            "rmse": round(float(np.sqrt(mse)), 6),
            "max_abs_diff": round(max_abs, 6),
            "mean_cosine_sim": round(cos, 6),
        }

    return {
        "n_samples": int(len(eval_samples)),
        "fp32_vs_pytorch": _diff_metrics(pt_out, fp32_out),
        "int8_vs_pytorch": _diff_metrics(pt_out, int8_out),
        "int8_vs_fp32": _diff_metrics(fp32_out, int8_out),
    }


def export_and_benchmark(
    ckpt_path: Path | None = None,
    onnx_dir: Path | None = None,
    n_calib: int = 128,
    n_iters: int = 300,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export FP32 & INT8 ONNX, verify numerical parity, and benchmark CPU latency."""
    ensure_dirs()
    onnx_dir = onnx_dir or (OUTPUTS_DIR / "onnx")
    onnx_dir.mkdir(parents=True, exist_ok=True)

    if dry_run or ckpt_path is None:
        model = SignalSanitizer()
        model.eval()
        rng = np.random.default_rng(42)
        calib = rng.normal(0.0, 1.0, size=(n_calib, 64, 640)).astype(np.float32)
        eval_x = rng.normal(0.0, 1.0, size=(32, 64, 640)).astype(np.float32)
    else:
        model, _ = load_sanitizer_from_checkpoint(ckpt_path)
        store = EEGBCIMemmapStore()
        sp = build_split(store, "subject_id_all_to_mi")
        rng = np.random.default_rng(42)
        cal_sel = rng.choice(sp.train_idx, size=min(n_calib, len(sp.train_idx)), replace=False)
        eval_sel = sp.test_idx[:64]
        calib = store.get_normalized_batch(cal_sel, norm="channel_zscore")
        eval_x = store.get_normalized_batch(eval_sel, norm="channel_zscore")

    fp32_path = onnx_dir / "sanitizer_fp32.onnx"
    int8_path = onnx_dir / "sanitizer_int8.onnx"

    export_fp32_onnx(model, fp32_path)
    quantize_int8_onnx(fp32_path, int8_path, calib)
    parity = verify_onnx_parity(model, fp32_path, int8_path, eval_x)

    n_cpus = os.cpu_count() or 4
    thread_configs = sorted({1, min(4, n_cpus), min(8, n_cpus)})
    latency_fp32 = [
        benchmark_ort_latency(fp32_path, eval_x, intra_threads=t, n_iters=n_iters)
        for t in thread_configs
    ]
    latency_int8 = [
        benchmark_ort_latency(int8_path, eval_x, intra_threads=t, n_iters=n_iters)
        for t in thread_configs
    ]

    report = {
        "dry_run": dry_run,
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "fp32_onnx_path": str(fp32_path),
        "fp32_size_kb": round(fp32_path.stat().st_size / 1024.0, 2),
        "int8_onnx_path": str(int8_path),
        "int8_size_kb": round(int8_path.stat().st_size / 1024.0, 2),
        "parity": parity,
        "cpu_latency_fp32": latency_fp32,
        "cpu_latency_int8": latency_int8,
    }
    if not dry_run:
        out_rep = REPORTS_DIR / "onnx_benchmark.json"
        out_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SignalSanitizer to FP32 & INT8 ONNX")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINTS_DIR / "signal_sanitizer.pt",
    )
    parser.add_argument("--onnx-dir", type=Path, default=OUTPUTS_DIR / "onnx")
    parser.add_argument("--n-calib", type=int, default=128)
    parser.add_argument("--n-iters", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    report = export_and_benchmark(
        ckpt_path=None if args.dry_run else args.checkpoint,
        onnx_dir=args.onnx_dir,
        n_calib=args.n_calib,
        n_iters=args.n_iters,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
