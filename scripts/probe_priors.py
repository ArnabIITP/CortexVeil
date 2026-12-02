"""Diagnostic probe: impact of task-specific bandpass and motor-strip spatial projection on baseline models."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from scipy.signal import firwin

from src.config import CHECKPOINTS_DIR
from src.dataset import EEGBCIMemmapStore, build_split, normalize_windows
from src.models.eegnet import EEGNet
from src.preprocess import CANONICAL_CHANNELS

MOTOR_CHANNELS = [
    i
    for i, ch in enumerate(CANONICAL_CHANNELS)
    if ch.startswith(("FC", "C", "CP"))
]


def load_ckpt_model(path: Path, device: torch.device) -> EEGNet:
    ckpt = torch.load(path, map_location=device, weights_only=True)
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
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def eval_transformed(
    store: EEGBCIMemmapStore,
    test_idx: np.ndarray,
    y_test: np.ndarray,
    model: EEGNet,
    device: torch.device,
    bp_kernel: torch.Tensor | None = None,
    motor_mask: torch.Tensor | None = None,
) -> float:
    correct = 0
    total = 0
    order = np.sort(test_idx)
    # Build aligned labels if sorted
    pos_map = {int(idx): int(lbl) for idx, lbl in zip(test_idx, y_test)}
    sorted_y = np.array([pos_map[int(i)] for i in order], dtype=np.int64)

    for s in range(0, len(order), 256):
        e = min(s + 256, len(order))
        x_np = store.get_normalized_batch(order[s:e], norm="channel_zscore")
        x = torch.from_numpy(x_np).to(device)
        if bp_kernel is not None:
            x = torch.nn.functional.conv1d(x, bp_kernel, padding=bp_kernel.shape[-1] // 2, groups=64)
        if motor_mask is not None:
            x = x * motor_mask
        # Re-standardize active channels after filtering
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + 1e-6
        if motor_mask is not None:
            x = ((x - mean) / std) * motor_mask
        else:
            x = (x - mean) / std
        preds = model(x).argmax(dim=1).cpu().numpy()
        correct += int((preds == sorted_y[s:e]).sum())
        total += e - s
    return correct / max(total, 1)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = EEGBCIMemmapStore()

    sp_id = build_split(store, "subject_id_all_to_mi")
    sp_m2 = build_split(store, "mi_2class_run_disjoint")
    sp_m4 = build_split(store, "mi_4class_run_disjoint")

    m_id = load_ckpt_model(CHECKPOINTS_DIR / "eegnet_subject_id_all_to_mi_channel_zscore.pt", device)
    m_m2 = load_ckpt_model(CHECKPOINTS_DIR / "eegnet_mi_2class_run_disjoint_channel_zscore.pt", device)
    m_m4 = load_ckpt_model(CHECKPOINTS_DIR / "eegnet_mi_4class_run_disjoint_channel_zscore.pt", device)

    taps = firwin(65, [7.5, 32.0], pass_zero=False, fs=160.0).astype(np.float32)
    bp_kernel = torch.from_numpy(taps).view(1, 1, -1).repeat(64, 1, 1).to(device)

    motor_mask = torch.zeros(1, 64, 1, device=device)
    motor_mask[:, MOTOR_CHANNELS, :] = 1.0

    y_id = store.meta["subject_id"][sp_id.test_idx]
    y_m2 = store.meta["task_label"][sp_m2.test_idx]
    y_m4 = store.meta["task_label"][sp_m4.test_idx]

    for label, bp, mask in [
        ("Raw (baseline)", None, None),
        ("FIR 7.5-32 Hz only", bp_kernel, None),
        ("Motor-strip 21ch only", None, motor_mask),
        ("FIR 7.5-32 Hz + Motor-strip 21ch", bp_kernel, motor_mask),
    ]:
        acc_id = eval_transformed(store, sp_id.test_idx, y_id, m_id, device, bp, mask)
        acc_m2 = eval_transformed(store, sp_m2.test_idx, y_m2, m_m2, device, bp, mask)
        acc_m4 = eval_transformed(store, sp_m4.test_idx, y_m4, m_m4, device, bp, mask)
        print(
            f"{label:34s} | SubjID={acc_id:6.2%} | MI-2={acc_m2:6.2%} | MI-4={acc_m4:6.2%}",
            flush=True,
        )


if __name__ == "__main__":
    main()
