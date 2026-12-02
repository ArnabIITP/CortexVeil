"""Train baseline Motor-Imagery utility classifiers (2-class and 4-class EEGNet)."""

from __future__ import annotations

import argparse
from typing import Literal

from src.config import CHECKPOINTS_DIR, REPORTS_DIR, ensure_dirs
from src.dataset import EEGBCIMemmapStore, NormMode, build_split
from src.trainer import TrainConfig, train_and_evaluate

MITask = Literal[
    "mi_2class_run_disjoint",
    "mi_2class_cross_subject",
    "mi_4class_run_disjoint",
    "mi_4class_cross_subject",
]


def run_mi_benchmark(
    task: MITask,
    norm: NormMode = "channel_zscore",
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    F1: int = 8,
    D: int = 2,
    dropout: float = 0.35,
    seed: int = 42,
) -> dict:
    """Train and evaluate an EEGNet Motor-Imagery utility classifier."""
    store = EEGBCIMemmapStore()
    split = build_split(store, task=task, seed=seed)
    cfg = TrainConfig(
        F1=F1,
        D=D,
        F2=F1 * D,
        dropout_rate=dropout,
        spatial_max_norm=1.0,
        linear_max_norm=0.5,
        norm=norm,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        weight_decay=1e-4,
        label_smoothing=0.0,
        patience=15,
        seed=seed,
    )
    tag = f"{task}_{norm}"
    ckpt_path = CHECKPOINTS_DIR / f"eegnet_{tag}.pt"
    report_path = REPORTS_DIR / f"metrics_{tag}.json"
    return train_and_evaluate(store, split, cfg, ckpt_path, report_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline MI utility classifiers")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "mi_2class_run_disjoint",
            "mi_2class_cross_subject",
            "mi_4class_run_disjoint",
            "mi_4class_cross_subject",
        ],
        choices=[
            "mi_2class_run_disjoint",
            "mi_2class_cross_subject",
            "mi_4class_run_disjoint",
            "mi_4class_cross_subject",
        ],
    )
    parser.add_argument(
        "--norm",
        default="channel_zscore",
        choices=["channel_zscore", "window_zscore", "uv_scale", "none"],
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--F1", type=int, default=8)
    parser.add_argument("--D", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    for task in args.tasks:
        run_mi_benchmark(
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
