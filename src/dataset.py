"""Memory-mapped dataset and leak-free split builders for EEGMMIDB benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import MI_ALL_RUNS, MI_LR_RUNS, PROCESSED_DIR

NormMode = Literal["channel_zscore", "window_zscore", "uv_scale", "none"]


@dataclass(frozen=True)
class SplitIndices:
    """Index arrays into the preprocessed memmap for train, validation, and test."""

    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    target_key: str
    valid_labels: tuple[int, ...]
    label_names: list[str]
    n_classes: int
    chance_acc: float


class EEGBCIMemmapStore:
    """Read-only accessor for preprocessed memmap signals and metadata."""

    def __init__(self, processed_dir: Path = PROCESSED_DIR) -> None:
        self.processed_dir = processed_dir
        summary_path = processed_dir / "preprocess_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(
                f"Missing {summary_path}. Run `python -m src.preprocess` first."
            )
        self.summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.n_windows = int(self.summary["n_windows"])
        self.n_channels = int(self.summary["n_channels"])
        self.n_samples = int(self.summary["window_samples"])

        self.signals = np.memmap(
            processed_dir / "signals.dat",
            dtype=np.float32,
            mode="r",
            shape=(self.n_windows, self.n_channels, self.n_samples),
        )
        meta = np.load(processed_dir / "metadata.npz")
        self.meta = {k: meta[k] for k in meta.files}

    def get_normalized_batch(
        self, indices: np.ndarray, norm: NormMode = "channel_zscore"
    ) -> np.ndarray:
        """Read and normalize a batch of windows ``(B, C, T)`` as float32."""
        x = np.array(self.signals[indices], dtype=np.float32, copy=True)
        return normalize_windows(x, norm=norm)


def normalize_windows(x: np.ndarray, norm: NormMode = "channel_zscore") -> np.ndarray:
    """Normalize EEG windows of shape ``(B, C, T)`` or ``(C, T)``."""
    if norm == "none":
        return x
    if norm == "uv_scale":
        return x * np.float32(0.02)
    if norm == "channel_zscore":
        mean = x.mean(axis=-1, keepdims=True)
        std = x.std(axis=-1, keepdims=True) + np.float32(1e-6)
        return (x - mean) / std
    if norm == "window_zscore":
        axes = (-2, -1)
        mean = x.mean(axis=axes, keepdims=True)
        std = x.std(axis=axes, keepdims=True) + np.float32(1e-6)
        return (x - mean) / std
    raise ValueError(f"Unsupported normalization mode: {norm}")


class IndexedEEGDataset(Dataset):
    """PyTorch Dataset backed by EEGBCIMemmapStore for a specific split subset."""

    def __init__(
        self,
        store: EEGBCIMemmapStore,
        indices: np.ndarray,
        labels: np.ndarray,
        norm: NormMode = "channel_zscore",
    ) -> None:
        self.store = store
        self.indices = indices.astype(np.int64, copy=False)
        self.labels = labels.astype(np.int64, copy=False)
        self.norm = norm

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        raw_idx = int(self.indices[idx])
        win = np.array(self.store.signals[raw_idx], dtype=np.float32, copy=True)
        win = normalize_windows(win, norm=self.norm)
        return torch.from_numpy(win), int(self.labels[idx])


def get_subject_splits(
    seed: int = 42, n_subjects: int = 109
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 87 / 11 / 11 subject-disjoint split for cross-subject utility."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_subjects)
    return perm[:87], perm[87:98], perm[98:]


def _split_runs_within_trial_tail(
    meta: dict[str, np.ndarray],
    base_mask: np.ndarray,
    val_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Split non-overlapping windows inside train runs chronologically per (subject, run)
    so the tail windows form validation without temporal overlap.
    """
    train_indices: list[int] = []
    val_indices: list[int] = []
    subj_arr = meta["subject_id"]
    run_arr = meta["run"]
    win_arr = meta["window_idx_in_run"]

    selected = np.flatnonzero(base_mask)
    pairs = sorted({(int(subj_arr[i]), int(run_arr[i])) for i in selected})
    # Group efficiently via dictionary
    grouped: dict[tuple[int, int], list[int]] = {p: [] for p in pairs}
    for i in selected:
        grouped[(int(subj_arr[i]), int(run_arr[i]))].append(int(i))

    for p in pairs:
        idxs = sorted(grouped[p], key=lambda k: int(win_arr[k]))
        n_val = max(1, int(round(len(idxs) * val_frac)))
        train_indices.extend(idxs[:-n_val])
        val_indices.extend(idxs[-n_val:])

    return np.asarray(train_indices, dtype=np.int64), np.asarray(
        val_indices, dtype=np.int64
    )


def build_split(
    store: EEGBCIMemmapStore,
    task: Literal[
        "subject_id_all_to_mi",
        "subject_id_mi_only",
        "mi_2class_run_disjoint",
        "mi_2class_cross_subject",
        "mi_4class_run_disjoint",
        "mi_4class_cross_subject",
    ],
    seed: int = 42,
) -> SplitIndices:
    """Build deterministic, leak-free train/val/test index splits for a benchmark task."""
    meta = store.meta
    run = meta["run"]
    subj = meta["subject_id"]
    task_label = meta["task_label"]

    if task == "subject_id_all_to_mi":
        train_idx = np.flatnonzero(np.isin(run, list(range(1, 11))))
        val_idx = np.flatnonzero(np.isin(run, [11, 13]))
        test_idx = np.flatnonzero(np.isin(run, [12, 14]))
        n_subj = int(subj.max()) + 1
        return SplitIndices(
            name=task,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            target_key="subject_id",
            valid_labels=tuple(range(n_subj)),
            label_names=[f"S{i + 1:03d}" for i in range(n_subj)],
            n_classes=n_subj,
            chance_acc=1.0 / n_subj,
        )

    if task == "subject_id_mi_only":
        train_val_mask = np.isin(run, [4, 6, 8, 10])
        train_idx, val_idx = _split_runs_within_trial_tail(
            meta, train_val_mask, val_frac=0.15
        )
        test_idx = np.flatnonzero(np.isin(run, [12, 14]))
        n_subj = int(subj.max()) + 1
        return SplitIndices(
            name=task,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            target_key="subject_id",
            valid_labels=tuple(range(n_subj)),
            label_names=[f"S{i + 1:03d}" for i in range(n_subj)],
            n_classes=n_subj,
            chance_acc=1.0 / n_subj,
        )

    if task == "mi_2class_run_disjoint":
        valid_mask = np.isin(task_label, [0, 1]) & np.isin(run, MI_LR_RUNS)
        train_val_mask = valid_mask & np.isin(run, [4, 8])
        train_idx, val_idx = _split_runs_within_trial_tail(
            meta, train_val_mask, val_frac=0.15
        )
        test_idx = np.flatnonzero(valid_mask & (run == 12))
        return SplitIndices(
            name=task,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            target_key="task_label",
            valid_labels=(0, 1),
            label_names=["left_fist", "right_fist"],
            n_classes=2,
            chance_acc=0.5,
        )

    if task == "mi_2class_cross_subject":
        valid_mask = np.isin(task_label, [0, 1]) & np.isin(run, MI_LR_RUNS)
        tr_s, va_s, te_s = get_subject_splits(seed=seed)
        return SplitIndices(
            name=task,
            train_idx=np.flatnonzero(valid_mask & np.isin(subj, tr_s)),
            val_idx=np.flatnonzero(valid_mask & np.isin(subj, va_s)),
            test_idx=np.flatnonzero(valid_mask & np.isin(subj, te_s)),
            target_key="task_label",
            valid_labels=(0, 1),
            label_names=["left_fist", "right_fist"],
            n_classes=2,
            chance_acc=0.5,
        )

    if task == "mi_4class_run_disjoint":
        valid_mask = np.isin(task_label, [0, 1, 2, 3]) & np.isin(run, MI_ALL_RUNS)
        train_val_mask = valid_mask & np.isin(run, [4, 6, 8, 10])
        train_idx, val_idx = _split_runs_within_trial_tail(
            meta, train_val_mask, val_frac=0.15
        )
        test_idx = np.flatnonzero(valid_mask & np.isin(run, [12, 14]))
        return SplitIndices(
            name=task,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            target_key="task_label",
            valid_labels=(0, 1, 2, 3),
            label_names=["left_fist", "right_fist", "both_fists", "both_feet"],
            n_classes=4,
            chance_acc=0.25,
        )

    if task == "mi_4class_cross_subject":
        valid_mask = np.isin(task_label, [0, 1, 2, 3]) & np.isin(run, MI_ALL_RUNS)
        tr_s, va_s, te_s = get_subject_splits(seed=seed)
        return SplitIndices(
            name=task,
            train_idx=np.flatnonzero(valid_mask & np.isin(subj, tr_s)),
            val_idx=np.flatnonzero(valid_mask & np.isin(subj, va_s)),
            test_idx=np.flatnonzero(valid_mask & np.isin(subj, te_s)),
            target_key="task_label",
            valid_labels=(0, 1, 2, 3),
            label_names=["left_fist", "right_fist", "both_fists", "both_feet"],
            n_classes=4,
            chance_acc=0.25,
        )

    raise ValueError(f"Unknown task: {task}")
