"""Shared PyTorch training and evaluation utilities for EEGNet benchmarks."""

from __future__ import annotations

import json
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from src.dataset import EEGBCIMemmapStore, NormMode, SplitIndices, normalize_windows
from src.models.eegnet import EEGNet


@dataclass
class TrainConfig:
    """Hyperparameters for training an EEGNet benchmark model."""

    F1: int = 16
    D: int = 2
    F2: int = 32
    kern_length: int = 79
    sep_kern_length: int = 15
    pool1: int = 4
    pool2: int = 8
    dropout_rate: float = 0.25
    spatial_max_norm: float | None = 1.0
    linear_max_norm: float | None = None
    norm: NormMode = "channel_zscore"
    batch_size: int = 128
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    patience: int = 10
    seed: int = 42


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ShardedSplitCache:
    """Sequential float16 normalized cache on disk for fast low-RAM training & evaluation."""

    def __init__(
        self,
        store: EEGBCIMemmapStore,
        split: SplitIndices,
        norm: NormMode,
        cache_dir: Path,
        seed: int,
    ) -> None:
        self.n_channels = store.n_channels
        self.n_samples = store.n_samples
        self.cache_dir = cache_dir
        self.n_shards = max(1, min(16, len(split.train_idx) // 512))
        self.rng = np.random.default_rng(seed)

        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        n_total = store.n_windows
        role = np.full(n_total, -1, dtype=np.int8)  # 0=train, 1=val, 2=test
        role[split.train_idx] = 0
        role[split.val_idx] = 1
        role[split.test_idx] = 2

        shard_assign = np.full(n_total, -1, dtype=np.int16)
        shards_for_perm = np.arange(len(split.train_idx)) % self.n_shards
        self.rng.shuffle(shards_for_perm)
        shard_assign[split.train_idx] = shards_for_perm.astype(np.int16)

        target_all = store.meta[split.target_key].astype(np.int64, copy=False)
        subj_all = store.meta["subject_id"].astype(np.int64, copy=False)

        self.shard_paths = [
            self.cache_dir / f"train_shard_{s:02d}.bin" for s in range(self.n_shards)
        ]
        self.shard_labels: list[list[int]] = [[] for _ in range(self.n_shards)]
        self.shard_counts = [0 for _ in range(self.n_shards)]

        self.val_path = self.cache_dir / "val.bin"
        self.test_path = self.cache_dir / "test.bin"
        val_y_list: list[np.ndarray] = []
        test_y_list: list[np.ndarray] = []
        test_subj_list: list[np.ndarray] = []

        shard_files = [open(p, "wb") for p in self.shard_paths]
        val_file = open(self.val_path, "wb")
        test_file = open(self.test_path, "wb")

        try:
            chunk_size = 2048
            for lo in range(0, n_total, chunk_size):
                hi = min(lo + chunk_size, n_total)
                sub_role = role[lo:hi]
                active_rel = np.flatnonzero(sub_role >= 0)
                if len(active_rel) == 0:
                    continue

                raw_chunk = np.array(store.signals[lo:hi], dtype=np.float32)
                norm_chunk = normalize_windows(raw_chunk[active_rel], norm=norm)
                norm_fp16 = np.clip(norm_chunk, -65000.0, 65000.0).astype(np.float16)

                abs_idx = lo + active_rel
                active_roles = sub_role[active_rel]

                tr_mask = active_roles == 0
                if np.any(tr_mask):
                    tr_abs = abs_idx[tr_mask]
                    tr_data = norm_fp16[tr_mask]
                    tr_shards = shard_assign[tr_abs]
                    tr_labels = target_all[tr_abs]
                    for s in range(self.n_shards):
                        sm = tr_shards == s
                        if np.any(sm):
                            shard_files[s].write(tr_data[sm].tobytes(order="C"))
                            self.shard_labels[s].extend(tr_labels[sm].tolist())
                            self.shard_counts[s] += int(np.sum(sm))

                va_mask = active_roles == 1
                if np.any(va_mask):
                    va_abs = abs_idx[va_mask]
                    val_file.write(norm_fp16[va_mask].tobytes(order="C"))
                    val_y_list.append(target_all[va_abs])

                te_mask = active_roles == 2
                if np.any(te_mask):
                    te_abs = abs_idx[te_mask]
                    test_file.write(norm_fp16[te_mask].tobytes(order="C"))
                    test_y_list.append(target_all[te_abs])
                    test_subj_list.append(subj_all[te_abs])
        finally:
            for f in shard_files:
                f.close()
            val_file.close()
            test_file.close()

        self.shard_label_arrs = [
            np.asarray(lbls, dtype=np.int64) for lbls in self.shard_labels
        ]
        self.val_labels = np.concatenate(val_y_list, axis=0)
        self.test_labels = np.concatenate(test_y_list, axis=0)
        self.test_subjects = np.concatenate(test_subj_list, axis=0)
        print(
            f"[cache] Built {self.n_shards}-shard float16 cache in {time.time() - t0:.1f}s "
            f"(train={sum(self.shard_counts):,}, val={len(self.val_labels):,}, "
            f"test={len(self.test_labels):,})",
            flush=True,
        )

    def iter_train_batches(self, batch_size: int):
        """Yield shuffled float32 training minibatches from random shard order."""
        shard_order = self.rng.permutation(self.n_shards)
        for s in shard_order:
            count = self.shard_counts[s]
            if count == 0:
                continue
            x_shard = np.fromfile(self.shard_paths[s], dtype=np.float16).reshape(
                count, self.n_channels, self.n_samples
            )
            y_shard = self.shard_label_arrs[s]
            perm = self.rng.permutation(count)
            for start in range(0, count, batch_size):
                sel = perm[start : start + batch_size]
                x_b = torch.from_numpy(x_shard[sel].astype(np.float32, copy=False))
                y_b = torch.from_numpy(y_shard[sel])
                yield x_b, y_b

    def iter_eval_batches(self, which: str, batch_size: int):
        """Yield sequential float32 evaluation minibatches from val or test binary."""
        path = self.val_path if which == "val" else self.test_path
        labels = self.val_labels if which == "val" else self.test_labels
        n = len(labels)
        elems_per_win = self.n_channels * self.n_samples
        bytes_per_win = elems_per_win * 2  # float16
        chunk_wins = max(batch_size, 1024)

        with open(path, "rb") as f:
            offset = 0
            while offset < n:
                take = min(chunk_wins, n - offset)
                buf = f.read(take * bytes_per_win)
                arr = np.frombuffer(buf, dtype=np.float16).reshape(
                    take, self.n_channels, self.n_samples
                )
                for start in range(0, take, batch_size):
                    end = min(start + batch_size, take)
                    x_b = torch.from_numpy(arr[start:end].astype(np.float32, copy=True))
                    y_b = torch.from_numpy(labels[offset + start : offset + end])
                    yield x_b, y_b
                offset += take

    def cleanup(self) -> None:
        """Delete temporary shard cache directory."""
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


@torch.no_grad()
def evaluate_cached(
    model: EEGNet,
    cache: ShardedSplitCache,
    which: str,
    n_classes: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run inference over val or test split in ``cache`` and compute classification metrics."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    labels = cache.val_labels if which == "val" else cache.test_labels
    total_loss = 0.0
    total_n = 0
    all_logits: list[np.ndarray] = []

    for x_b, y_b in cache.iter_eval_batches(which, batch_size=batch_size):
        x_b = x_b.to(device, non_blocking=True)
        y_b = y_b.to(device, dtype=torch.long, non_blocking=True)
        logits = model(x_b)
        loss = criterion(logits, y_b)
        bs = int(y_b.size(0))
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_logits.append(logits.detach().cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    probs = _softmax_np(logits_np)
    preds = np.argmax(logits_np, axis=1)

    top1 = float((preds == labels).mean())
    bal_acc = float(balanced_accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))

    metrics: dict[str, Any] = {
        "n_samples": int(total_n),
        "loss": round(total_loss / max(total_n, 1), 5),
        "top1_acc": round(top1, 5),
        "balanced_acc": round(bal_acc, 5),
        "macro_f1": round(macro_f1, 5),
        "mean_confidence": round(float(np.max(probs, axis=1).mean()), 5),
    }

    if n_classes >= 5:
        top5_preds = np.argsort(logits_np, axis=1)[:, -5:]
        top5 = float(
            np.mean([labels[i] in top5_preds[i] for i in range(len(labels))])
        )
        metrics["top5_acc"] = round(top5, 5)

    return metrics, preds, probs


def compute_per_subject_stats(
    labels: np.ndarray,
    preds: np.ndarray,
    subject_ids: np.ndarray,
) -> dict[str, Any]:
    """Compute distribution of accuracy across subjects in the evaluated split."""
    unique_subjs = np.unique(subject_ids)
    per_subj: dict[str, float] = {}
    accs: list[float] = []
    for s in unique_subjs:
        mask = subject_ids == s
        acc = float((preds[mask] == labels[mask]).mean())
        per_subj[f"S{int(s) + 1:03d}"] = round(acc, 4)
        accs.append(acc)

    arr = np.asarray(accs, dtype=np.float64)
    return {
        "n_evaluated_subjects": int(len(unique_subjs)),
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std()), 5),
        "min": round(float(arr.min()), 5),
        "p10": round(float(np.percentile(arr, 10)), 5),
        "median": round(float(np.median(arr)), 5),
        "p90": round(float(np.percentile(arr, 90)), 5),
        "max": round(float(arr.max()), 5),
        "subjects_above_90pct": int(np.sum(arr >= 0.90)),
        "per_subject_acc": per_subj,
    }


def train_and_evaluate(
    store: EEGBCIMemmapStore,
    split: SplitIndices,
    cfg: TrainConfig,
    checkpoint_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Train EEGNet on ``split``, checkpoint best validation model, and evaluate test."""
    t0 = time.time()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = EEGNet(
        n_channels=store.n_channels,
        n_samples=store.n_samples,
        n_classes=split.n_classes,
        F1=cfg.F1,
        D=cfg.D,
        F2=cfg.F2,
        kern_length=cfg.kern_length,
        sep_kern_length=cfg.sep_kern_length,
        pool1=cfg.pool1,
        pool2=cfg.pool2,
        dropout_rate=cfg.dropout_rate,
        spatial_max_norm=cfg.spatial_max_norm,
        linear_max_norm=cfg.linear_max_norm,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.05
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    best_val_acc = -1.0
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, Any]] = []

    print(
        f"[train] {split.name} | device={device} | params={n_params:,} | "
        f"train={len(split.train_idx):,} val={len(split.val_idx):,} test={len(split.test_idx):,} | "
        f"classes={split.n_classes} (chance={split.chance_acc:.4%})",
        flush=True,
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    cache_dir = store.processed_dir / f"_tmp_cache_{split.name}_{cfg.norm}"
    cache = ShardedSplitCache(store, split, cfg.norm, cache_dir=cache_dir, seed=cfg.seed)

    try:
        for epoch in range(1, cfg.epochs + 1):
            ep_t0 = time.time()
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_n = 0

            for x_b, y_b in cache.iter_train_batches(batch_size=cfg.batch_size):
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, dtype=torch.long, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x_b)
                loss = criterion(logits, y_b)
                loss.backward()
                optimizer.step()
                model.apply_constraints_()

                bs = int(y_b.size(0))
                train_loss += float(loss.item()) * bs
                train_correct += int((logits.argmax(dim=1) == y_b).sum().item())
                train_n += bs

            scheduler.step()
            val_metrics, _, _ = evaluate_cached(
                model, cache, "val", split.n_classes, cfg.batch_size, device
            )

            tr_loss = train_loss / max(train_n, 1)
            tr_acc = train_correct / max(train_n, 1)
            val_acc = val_metrics["top1_acc"]
            ep_sec = time.time() - ep_t0

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(tr_loss, 5),
                    "train_acc": round(tr_acc, 5),
                    "val_loss": val_metrics["loss"],
                    "val_acc": val_acc,
                    "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
                    "sec": round(ep_sec, 2),
                }
            )

            improved = val_acc > best_val_acc
            if improved:
                best_val_acc = val_acc
                best_epoch = epoch
                stale_epochs = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": asdict(cfg),
                        "split_name": split.name,
                        "n_channels": store.n_channels,
                        "n_samples": store.n_samples,
                        "n_classes": split.n_classes,
                        "label_names": split.label_names,
                        "best_epoch": best_epoch,
                        "best_val_acc": best_val_acc,
                    },
                    checkpoint_path,
                )
            else:
                stale_epochs += 1

            if epoch == 1 or epoch % 5 == 0 or improved or epoch == cfg.epochs:
                print(
                    f"  epoch {epoch:02d}/{cfg.epochs} | "
                    f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.2%} | "
                    f"val_loss={val_metrics['loss']:.4f} val_acc={val_acc:.2%} | "
                    f"{ep_sec:.1f}s{' *' if improved else ''}",
                    flush=True,
                )

            if stale_epochs >= cfg.patience:
                print(
                    f"  early stopping at epoch {epoch} (best epoch={best_epoch})",
                    flush=True,
                )
                break

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

        val_metrics, _, _ = evaluate_cached(
            model, cache, "val", split.n_classes, cfg.batch_size, device
        )
        test_metrics, test_preds, _ = evaluate_cached(
            model, cache, "test", split.n_classes, cfg.batch_size, device
        )
        per_subject = compute_per_subject_stats(
            cache.test_labels, test_preds, cache.test_subjects
        )
        test_labels_ref = cache.test_labels.copy()
    finally:
        cache.cleanup()

    extra: dict[str, Any] = {}
    if split.n_classes <= 10:
        cm = confusion_matrix(
            test_labels_ref, test_preds, labels=list(range(split.n_classes))
        )
        extra["confusion_matrix"] = cm.tolist()

    result = {
        "task": split.name,
        "n_classes": split.n_classes,
        "label_names": split.label_names,
        "chance_acc": round(split.chance_acc, 6),
        "n_params": n_params,
        "device": str(device),
        "config": asdict(cfg),
        "split_sizes": {
            "train": int(len(split.train_idx)),
            "val": int(len(split.val_idx)),
            "test": int(len(split.test_idx)),
        },
        "best_epoch": best_epoch,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "per_subject_summary": {
            k: v for k, v in per_subject.items() if k != "per_subject_acc"
        },
        "per_subject_acc": per_subject["per_subject_acc"],
        **extra,
        "history": history,
        "checkpoint_path": str(checkpoint_path),
        "total_train_sec": round(time.time() - t0, 2),
    }

    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[done] {split.name} | best_ep={best_epoch} | "
        f"test_top1={test_metrics['top1_acc']:.2%} "
        f"(chance={split.chance_acc:.2%}) | "
        f"macro_f1={test_metrics['macro_f1']:.4f} | "
        f"saved -> {report_path}",
        flush=True,
    )
    return result
