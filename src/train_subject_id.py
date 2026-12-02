"""Train baseline EEGNet Subject-ID attackers (109 subjects) to quantify biometric leakage."""

from __future__ import annotations

import argparse
from typing import Literal

from src.config import CHECKPOINTS_DIR, REPORTS_DIR, ensure_dirs
from src.dataset import EEGBCIMemmapStore, NormMode, build_split
from src.trainer import TrainConfig, train_and_evaluate


def run_subject_id_benchmark(
    task: Literal["subject_id_all_to_mi", "subject_id_mi_only"],
    norm: NormMode = "channel_zscore",
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    F1: int = 16,
    D: int = 2,
    dropout: float = 0.25,
    seed: int = 42,
) -> dict:
    """Train and evaluate a 109-class EEGNet Subject-ID attacker."""
    store = EEGBCIMemmapStore()
    split = build_split(store, task=task, seed=seed)
    cfg = TrainConfig(
        F1=F1,
        D=D,
        F2=F1 * D,
        dropout_rate=dropout,
        spatial_max_norm=1.0,
        linear_max_norm=None,
        norm=norm,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        weight_decay=1e-4,
        label_smoothing=0.0,
        patience=12,
        seed=seed,
    )
    tag = f"{task}_{norm}"
    ckpt_path = CHECKPOINTS_DIR / f"eegnet_{tag}.pt"
    report_path = REPORTS_DIR / f"metrics_{tag}.json"
    return train_and_evaluate(store, split, cfg, ckpt_path, report_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 109-subject EEGNet ID attacker")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["subject_id_all_to_mi", "subject_id_mi_only"],
        choices=["subject_id_all_to_mi", "subject_id_mi_only"],
    )
    parser.add_argument(
        "--norm",
        default="channel_zscore",
        choices=["channel_zscore", "window_zscore", "uv_scale", "none"],
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--F1", type=int, default=16)
    parser.add_argument("--D", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    for task in args.tasks:
        run_subject_id_benchmark(
            task=task,
            norm=args.norm,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            F1=args.F1,
            D=args.D,
            dropout=args.dropout,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
