"""Unit and integration checks for EEGNet, preprocessing, and leak-free splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.config import MNE_DATA_DIR
from src.dataset import EEGBCIMemmapStore, build_split, normalize_windows
from src.export_onnx import (
    benchmark_ort_latency,
    export_fp32_onnx,
    quantize_int8_onnx,
    verify_onnx_parity,
)
from src.models.eegnet import EEGNet
from src.models.sanitizer import SignalSanitizer
from src.preprocess import preprocess_and_cache


def test_eegnet_shapes_and_constraints() -> None:
    model = EEGNet(
        n_channels=64,
        n_samples=640,
        n_classes=109,
        F1=16,
        D=2,
        F2=32,
        spatial_max_norm=1.0,
        linear_max_norm=None,
    )
    x = torch.randn(4, 64, 640)
    logits = model(x)
    assert logits.shape == (4, 109)

    feats = model.extract_features(x)
    assert feats.shape == (4, model.feature_dim)

    with torch.no_grad():
        model.block1[2].weight.mul_(10.0)
    model.apply_constraints_()
    norms = model.block1[2].weight.norm(2, dim=(1, 2, 3))
    assert torch.all(norms <= 1.0 + 1e-5)


def test_normalize_windows_invariants() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(loc=50.0, scale=20.0, size=(3, 64, 640)).astype(np.float32)

    xc = normalize_windows(x, "channel_zscore")
    assert xc.shape == x.shape
    assert np.allclose(xc.mean(axis=-1), 0.0, atol=1e-4)
    assert np.allclose(xc.std(axis=-1), 1.0, atol=1e-3)

    xw = normalize_windows(x, "window_zscore")
    assert np.allclose(xw.mean(axis=(-2, -1)), 0.0, atol=1e-4)
    assert np.allclose(xw.std(axis=(-2, -1)), 1.0, atol=1e-3)


def test_preprocess_and_disjoint_splits_on_s001(tmp_path: Path) -> None:
    s001_r04 = (
        MNE_DATA_DIR
        / "MNE-eegbci-data"
        / "files"
        / "eegmmidb"
        / "1.0.0"
        / "S001"
        / "S001R04.edf"
    )
    if not s001_r04.is_file():
        return

    out_dir = tmp_path / "proc"
    summary = preprocess_and_cache(
        subjects=[1, 2, 3, 4, 5],
        runs=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
        out_dir=out_dir,
    )
    assert summary["n_windows"] > 100
    assert summary["nan_elements_fixed"] == 0

    store = EEGBCIMemmapStore(processed_dir=out_dir)
    assert store.signals.shape == (summary["n_windows"], 64, 640)

    for task in (
        "subject_id_all_to_mi",
        "subject_id_mi_only",
        "mi_2class_run_disjoint",
        "mi_4class_run_disjoint",
    ):
        sp = build_split(store, task=task)
        tr = set(sp.train_idx.tolist())
        va = set(sp.val_idx.tolist())
        te = set(sp.test_idx.tolist())
        assert len(tr) > 0 and len(va) > 0 and len(te) > 0
        assert tr.isdisjoint(va)
        assert tr.isdisjoint(te)
        assert va.isdisjoint(te)


def test_sanitizer_and_onnx_export_cpu(tmp_path: Path) -> None:
    model = SignalSanitizer(n_channels=64, bottleneck_dim=16).eval()
    rng = np.random.default_rng(123)
    calib = rng.normal(0.0, 1.0, size=(16, 64, 640)).astype(np.float32)

    with torch.no_grad():
        out = model(torch.from_numpy(calib[:4]))
        latent = model.encode_latent(torch.from_numpy(calib[:4]))
    assert out.shape == (4, 64, 640)
    assert latent.shape == (4, 16, 640)
    assert torch.allclose(out.mean(dim=-1), torch.zeros(4, 64), atol=1e-4)
    stds = out.std(dim=-1, unbiased=False)
    active = stds > 1e-4
    assert bool(active.any())
    assert torch.allclose(stds[active], torch.ones_like(stds[active]), atol=1e-3)

    fp32_path = export_fp32_onnx(model, tmp_path / "sanitizer_fp32.onnx")
    int8_path = quantize_int8_onnx(fp32_path, tmp_path / "sanitizer_int8.onnx", calib)
    parity = verify_onnx_parity(model, fp32_path, int8_path, calib[:8])
    assert parity["fp32_vs_pytorch"]["mean_cosine_sim"] > 0.9999
    assert parity["int8_vs_fp32"]["mean_cosine_sim"] > 0.999

    lat_fp32 = benchmark_ort_latency(fp32_path, calib, intra_threads=4, n_warmup=5, n_iters=30)
    lat_int8 = benchmark_ort_latency(int8_path, calib, intra_threads=4, n_warmup=5, n_iters=30)
    assert lat_fp32["mean_ms"] < 20.0
    assert lat_int8["mean_ms"] < 20.0
