"""Min-max adversarial training of SignalSanitizer (privacy vs. Motor-Imagery utility)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CHECKPOINTS_DIR, REPORTS_DIR, ensure_dirs
from src.dataset import EEGBCIMemmapStore, build_split
from src.models.eegnet import EEGNet
from src.models.sanitizer import DEFAULT_BANDS_HZ, SignalSanitizer
from src.trainer import ShardedSplitCache, set_seed


@dataclass
class SanitizerTrainConfig:
    """Hyperparameters for min-max adversarial sanitizer training."""

    bottleneck_dim: int = 16
    fir_taps: int = 65
    adv_blocks: int = 2
    freeze_fir: bool = True
    epochs: int = 20
    steps_per_epoch: int = 80
    batch_size_id: int = 128
    batch_size_mi: int = 64
    n_adv_steps: int = 2
    lr_san: float = 2e-3
    lr_adv: float = 1.5e-3
    weight_decay: float = 1e-4
    lambda_mi2: float = 1.4
    lambda_mi4: float = 0.9
    lambda_adv_online: float = 1.6
    lambda_adv_frozen: float = 0.5
    lambda_proto: float = 0.25
    warmup_epochs: int = 3
    seed: int = 42


def load_pretrained_eegnet(
    ckpt_path: Path, device: torch.device, requires_grad: bool = False
) -> EEGNet:
    """Load a trained EEGNet checkpoint onto ``device``."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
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
    for p in model.parameters():
        p.requires_grad_(requires_grad)
    if not requires_grad:
        model.eval()
    return model


def uniform_kl_loss(logits: torch.Tensor) -> torch.Tensor:
    """KL(Uniform || softmax(logits)) up to additive constant log(C)."""
    return -F.log_softmax(logits, dim=-1).mean()


def subject_prototype_collapse_loss(
    feats: torch.Tensor, subject_ids: torch.Tensor
) -> torch.Tensor:
    """Pull per-subject feature centroids in the minibatch toward the global centroid."""
    feats_norm = F.normalize(feats, p=2, dim=1)
    global_mean = feats_norm.mean(dim=0, keepdim=True)
    unique_subjs = torch.unique(subject_ids)
    total = feats_norm.new_zeros(())
    count = 0
    for s in unique_subjs:
        mask = subject_ids == s
        if int(mask.sum().item()) >= 2:
            subj_mean = feats_norm[mask].mean(dim=0, keepdim=True)
            total = total + F.mse_loss(subj_mean, global_mean)
            count += 1
    return total / max(count, 1)


def _infinite_shard_batches(cache: ShardedSplitCache, batch_size: int):
    while True:
        for x_b, y_b in cache.iter_train_batches(batch_size=batch_size):
            yield x_b, y_b


@torch.no_grad()
def evaluate_sanitizer_val(
    sanitizer: SignalSanitizer,
    id_cache: ShardedSplitCache,
    mi_cache: ShardedSplitCache,
    a_frozen: EEGNet,
    a_online: EEGNet,
    m_mi2: EEGNet,
    m_mi4: EEGNet,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate frozen/online attacker and MI-2/MI-4 decoders on validation splits."""
    sanitizer.eval()
    a_frozen.eval()
    a_online.eval()
    m_mi2.eval()
    m_mi4.eval()

    def _eval_acc(cache: ShardedSplitCache, which: str, model: EEGNet, filter_lt2: bool = False) -> float:
        correct = 0
        total = 0
        for x_b, y_b in cache.iter_eval_batches(which, batch_size=128):
            if filter_lt2:
                mask = y_b < 2
                if not bool(mask.any()):
                    continue
                x_b = x_b[mask]
                y_b = y_b[mask]
            x_b = x_b.to(device, non_blocking=True)
            y_b = y_b.to(device, dtype=torch.long, non_blocking=True)
            x_san = sanitizer(x_b)
            preds = model(x_san).argmax(dim=1)
            correct += int((preds == y_b).sum().item())
            total += int(y_b.size(0))
        return correct / max(total, 1)

    val_id_frozen = _eval_acc(id_cache, "val", a_frozen)
    val_id_online = _eval_acc(id_cache, "val", a_online)
    val_mi4 = _eval_acc(mi_cache, "val", m_mi4)
    val_mi2 = _eval_acc(mi_cache, "val", m_mi2, filter_lt2=True)
    return {
        "val_id_frozen": round(val_id_frozen, 5),
        "val_id_online": round(val_id_online, 5),
        "val_mi2": round(val_mi2, 5),
        "val_mi4": round(val_mi4, 5),
    }


def train_sanitizer(cfg: SanitizerTrainConfig) -> dict[str, Any]:
    """Train SignalSanitizer adversarially against A_online + A_frozen while preserving MI-2/MI-4."""
    t0 = time.time()
    ensure_dirs()
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    store = EEGBCIMemmapStore()
    sp_id = build_split(store, "subject_id_all_to_mi", seed=cfg.seed)
    sp_mi4 = build_split(store, "mi_4class_run_disjoint", seed=cfg.seed)

    id_ckpt = CHECKPOINTS_DIR / "eegnet_subject_id_all_to_mi_channel_zscore.pt"
    mi2_ckpt = CHECKPOINTS_DIR / "eegnet_mi_2class_run_disjoint_channel_zscore.pt"
    mi4_ckpt = CHECKPOINTS_DIR / "eegnet_mi_4class_run_disjoint_channel_zscore.pt"

    a_frozen = load_pretrained_eegnet(id_ckpt, device, requires_grad=False)
    m_mi2 = load_pretrained_eegnet(mi2_ckpt, device, requires_grad=False)
    m_mi4 = load_pretrained_eegnet(mi4_ckpt, device, requires_grad=False)

    # Online adaptive attacker initialized from A_frozen so it immediately tracks shifted representations
    a_online = load_pretrained_eegnet(id_ckpt, device, requires_grad=True)

    sanitizer = SignalSanitizer(
        n_channels=store.n_channels,
        bottleneck_dim=cfg.bottleneck_dim,
        fir_taps=cfg.fir_taps,
        fs=float(store.summary["target_sfreq"]),
        bands_hz=DEFAULT_BANDS_HZ,
        freeze_fir=cfg.freeze_fir,
        adv_blocks=cfg.adv_blocks,
        output_zscore=True,
    ).to(device)

    san_params = [p for p in sanitizer.parameters() if p.requires_grad]
    n_san_params = sum(p.numel() for p in san_params)
    n_total_params = sum(p.numel() for p in sanitizer.parameters())

    opt_san = torch.optim.AdamW(san_params, lr=cfg.lr_san, weight_decay=cfg.weight_decay)
    sched_san = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_san, T_max=cfg.epochs, eta_min=cfg.lr_san * 0.1
    )
    opt_adv = torch.optim.AdamW(
        a_online.parameters(), lr=cfg.lr_adv, weight_decay=cfg.weight_decay
    )

    id_cache_dir = store.processed_dir / "_tmp_san_id_cache"
    mi_cache_dir = store.processed_dir / "_tmp_san_mi_cache"
    id_cache = ShardedSplitCache(store, sp_id, "channel_zscore", id_cache_dir, cfg.seed)
    mi_cache = ShardedSplitCache(store, sp_mi4, "channel_zscore", mi_cache_dir, cfg.seed + 1)

    ckpt_path = CHECKPOINTS_DIR / "signal_sanitizer.pt"
    report_path = REPORTS_DIR / "sanitizer_train_report.json"

    print(
        f"[sanitizer] device={device} | trainable_params={n_san_params:,} "
        f"(total={n_total_params:,}) | bottleneck_dim={cfg.bottleneck_dim} | "
        f"epochs={cfg.epochs} x {cfg.steps_per_epoch} steps (adv_steps={cfg.n_adv_steps})",
        flush=True,
    )

    best_score = -1e9
    best_epoch = 0
    history: list[dict[str, Any]] = []

    try:
        init_metrics = evaluate_sanitizer_val(
            sanitizer, id_cache, mi_cache, a_frozen, a_online, m_mi2, m_mi4, device
        )
        print(f"  epoch 00 (init) | {init_metrics}", flush=True)

        id_iter = _infinite_shard_batches(id_cache, cfg.batch_size_id)
        mi_iter = _infinite_shard_batches(mi_cache, cfg.batch_size_mi)

        for epoch in range(1, cfg.epochs + 1):
            ep_t0 = time.time()
            priv_scale = min(1.0, epoch / max(cfg.warmup_epochs, 1))

            ep_adv_loss = 0.0
            ep_util_loss = 0.0
            ep_priv_loss = 0.0

            for _step in range(cfg.steps_per_epoch):
                # 1. Adaptive attacker updates on detached sanitized EEG
                sanitizer.eval()
                a_online.train()
                for _ in range(cfg.n_adv_steps):
                    x_id_b, y_id_b = next(id_iter)
                    x_id_b = x_id_b.to(device, non_blocking=True)
                    y_id_b = y_id_b.to(device, dtype=torch.long, non_blocking=True)
                    with torch.no_grad():
                        x_id_san_det = sanitizer(x_id_b)
                    opt_adv.zero_grad(set_to_none=True)
                    logits_adv = a_online(x_id_san_det)
                    loss_adv_step = F.cross_entropy(logits_adv, y_id_b)
                    loss_adv_step.backward()
                    opt_adv.step()
                    a_online.apply_constraints_()
                    ep_adv_loss += float(loss_adv_step.item()) / cfg.n_adv_steps

                # 2. Sanitizer update: preserve MI-2 & MI-4 utility, crush online & frozen Subject-ID
                sanitizer.train()
                a_online.eval()

                x_id_b, y_id_b = next(id_iter)
                x_id_b = x_id_b.to(device, non_blocking=True)
                y_id_b = y_id_b.to(device, dtype=torch.long, non_blocking=True)

                x_mi_b, y_mi4_b = next(mi_iter)
                x_mi_b = x_mi_b.to(device, non_blocking=True)
                y_mi4_b = y_mi4_b.to(device, dtype=torch.long, non_blocking=True)

                opt_san.zero_grad(set_to_none=True)

                x_mi_san = sanitizer(x_mi_b)
                loss_mi4 = F.cross_entropy(m_mi4(x_mi_san), y_mi4_b)
                lr_mask = y_mi4_b < 2
                if bool(lr_mask.any()):
                    loss_mi2 = F.cross_entropy(m_mi2(x_mi_san[lr_mask]), y_mi4_b[lr_mask])
                else:
                    loss_mi2 = loss_mi4.new_zeros(())
                loss_util = cfg.lambda_mi2 * loss_mi2 + cfg.lambda_mi4 * loss_mi4

                x_id_san = sanitizer(x_id_b)
                feats_online = a_online.extract_features(x_id_san)
                logits_online = a_online.classifier(feats_online)
                logits_frozen = a_frozen(x_id_san)

                loss_kl_on = uniform_kl_loss(logits_online)
                loss_kl_fr = uniform_kl_loss(logits_frozen)
                loss_proto = subject_prototype_collapse_loss(feats_online, y_id_b)
                loss_priv = (
                    cfg.lambda_adv_online * loss_kl_on
                    + cfg.lambda_adv_frozen * loss_kl_fr
                    + cfg.lambda_proto * loss_proto
                )

                total_loss = loss_util + priv_scale * loss_priv
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(san_params, max_norm=5.0)
                opt_san.step()

                ep_util_loss += float(loss_util.item())
                ep_priv_loss += float(loss_priv.item())

            sched_san.step()
            val_m = evaluate_sanitizer_val(
                sanitizer, id_cache, mi_cache, a_frozen, a_online, m_mi2, m_mi4, device
            )
            worst_id = max(val_m["val_id_online"], val_m["val_id_frozen"])
            score = (val_m["val_mi2"] + val_m["val_mi4"]) - 2.0 * worst_id
            ep_sec = time.time() - ep_t0

            row = {
                "epoch": epoch,
                "priv_scale": round(priv_scale, 3),
                "adv_loss": round(ep_adv_loss / cfg.steps_per_epoch, 4),
                "util_loss": round(ep_util_loss / cfg.steps_per_epoch, 4),
                "priv_loss": round(ep_priv_loss / cfg.steps_per_epoch, 4),
                **val_m,
                "score": round(score, 5),
                "sec": round(ep_sec, 2),
            }
            history.append(row)

            improved = (epoch >= cfg.warmup_epochs) and (score > best_score)
            if improved:
                best_score = score
                best_epoch = epoch
                torch.save(
                    {
                        "sanitizer_state_dict": sanitizer.state_dict(),
                        "sanitizer_config": {
                            "n_channels": store.n_channels,
                            "bottleneck_dim": cfg.bottleneck_dim,
                            "fir_taps": cfg.fir_taps,
                            "fs": float(store.summary["target_sfreq"]),
                            "bands_hz": [list(b) for b in DEFAULT_BANDS_HZ],
                            "freeze_fir": cfg.freeze_fir,
                            "adv_blocks": cfg.adv_blocks,
                            "output_zscore": True,
                        },
                        "train_config": asdict(cfg),
                        "best_epoch": best_epoch,
                        "best_score": best_score,
                        "val_metrics": val_m,
                    },
                    ckpt_path,
                )

            print(
                f"  epoch {epoch:02d}/{cfg.epochs} | "
                f"id_frz={val_m['val_id_frozen']:.2%} id_onl={val_m['val_id_online']:.2%} | "
                f"mi2={val_m['val_mi2']:.2%} mi4={val_m['val_mi4']:.2%} | "
                f"score={score:.3f} | {ep_sec:.1f}s{' *' if improved else ''}",
                flush=True,
            )

        summary = {
            "train_config": asdict(cfg),
            "n_trainable_params": n_san_params,
            "n_total_params": n_total_params,
            "best_epoch": best_epoch,
            "best_score": round(best_score, 5),
            "init_val": init_metrics,
            "history": history,
            "checkpoint_path": str(ckpt_path),
            "total_train_sec": round(time.time() - t0, 2),
        }
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[done] Best sanitizer epoch={best_epoch} | saved -> {ckpt_path}", flush=True)
        return summary
    finally:
        id_cache.cleanup()
        mi_cache.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train min-max adversarial SignalSanitizer")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    parser.add_argument("--bottleneck-dim", type=int, default=16)
    parser.add_argument("--n-adv-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = SanitizerTrainConfig(
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        bottleneck_dim=args.bottleneck_dim,
        n_adv_steps=args.n_adv_steps,
        seed=args.seed,
    )
    train_sanitizer(cfg)


if __name__ == "__main__":
    main()
