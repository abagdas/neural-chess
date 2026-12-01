from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm

from src.encoding import unpack_batch_to_tensor
from src.model import save_checkpoint


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup over the first warmup_ratio steps, followed by cosine decay."""
    total_steps = max(1, total_steps)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _compute_losses_and_counts(
    policy_logits: torch.Tensor,
    value_pred: torch.Tensor,
    policy_target: torch.Tensor,
    value_target: torch.Tensor,
    value_weight: float,
) -> tuple[torch.Tensor, float, float, int, int, float]:
    policy_loss = F.cross_entropy(policy_logits, policy_target)
    value_loss = F.mse_loss(value_pred, value_target)
    total_loss = policy_loss + value_weight * value_loss

    with torch.no_grad():
        top5 = policy_logits.topk(5, dim=1).indices
        top1_correct = int((top5[:, 0] == policy_target).sum().item())
        top5_correct = int((top5 == policy_target.unsqueeze(1)).any(dim=1).sum().item())
        val_abs_err = float((value_pred - value_target).abs().sum().item())

    return (
        total_loss,
        float(policy_loss.item()),
        float(value_loss.item()),
        top1_correct,
        top5_correct,
        val_abs_err,
    )


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    value_weight: float,
    grad_clip: float,
    epoch: int,
    total_epochs: int,
) -> dict[str, float]:
    model.train()

    sum_total_loss = 0.0
    sum_policy_loss = 0.0
    sum_value_loss = 0.0
    sum_top1 = 0
    sum_top5 = 0
    sum_val_ae = 0.0
    total_samples = 0

    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch:02d}/{total_epochs:02d} [train]",
        leave=False,
    )

    for pieces, meta, policy_target, value_target in pbar:
        bsz = int(policy_target.shape[0])
        pieces = pieces.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        policy_target = policy_target.to(device, non_blocking=True)
        value_target = value_target.to(device, non_blocking=True)

        # Unpack compact (B, 64) + (B, 2) tensors into (B, 18, 8, 8) directly on device
        x = unpack_batch_to_tensor(pieces, meta)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_enabled,
        ):
            policy_logits, value_pred = model(x)
            (
                loss,
                p_loss,
                v_loss,
                top1_c,
                top5_c,
                val_ae,
            ) = _compute_losses_and_counts(
                policy_logits,
                value_pred,
                policy_target,
                value_target,
                value_weight=value_weight,
            )

        if scaler.is_enabled():
            prev_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                scheduler.step()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            scheduler.step()

        sum_total_loss += float(loss.item()) * bsz
        sum_policy_loss += p_loss * bsz
        sum_value_loss += v_loss * bsz
        sum_top1 += top1_c
        sum_top5 += top5_c
        sum_val_ae += val_ae
        total_samples += bsz

        if total_samples > 0:
            pbar.set_postfix(
                loss=f"{sum_total_loss / total_samples:.3f}",
                top1=f"{100.0 * sum_top1 / total_samples:.1f}%",
                mae=f"{sum_val_ae / total_samples:.3f}",
            )

    denom = max(1, total_samples)
    return {
        "total_loss": sum_total_loss / denom,
        "policy_loss": sum_policy_loss / denom,
        "value_loss": sum_value_loss / denom,
        "policy_top1": 100.0 * sum_top1 / denom,
        "policy_top5": 100.0 * sum_top5 / denom,
        "value_mae": sum_val_ae / denom,
    }


@torch.inference_mode()
def validate(
    model: nn.Module,
    dataloader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    value_weight: float,
) -> dict[str, float]:
    model.eval()

    sum_total_loss = 0.0
    sum_policy_loss = 0.0
    sum_value_loss = 0.0
    sum_top1 = 0
    sum_top5 = 0
    sum_val_ae = 0.0
    total_samples = 0

    for pieces, meta, policy_target, value_target in dataloader:
        bsz = int(policy_target.shape[0])
        pieces = pieces.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        policy_target = policy_target.to(device, non_blocking=True)
        value_target = value_target.to(device, non_blocking=True)

        x = unpack_batch_to_tensor(pieces, meta)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_enabled,
        ):
            policy_logits, value_pred = model(x)
            (
                loss,
                p_loss,
                v_loss,
                top1_c,
                top5_c,
                val_ae,
            ) = _compute_losses_and_counts(
                policy_logits,
                value_pred,
                policy_target,
                value_target,
                value_weight=value_weight,
            )

        sum_total_loss += float(loss.item()) * bsz
        sum_policy_loss += p_loss * bsz
        sum_value_loss += v_loss * bsz
        sum_top1 += top1_c
        sum_top5 += top5_c
        sum_val_ae += val_ae
        total_samples += bsz

    denom = max(1, total_samples)
    return {
        "total_loss": sum_total_loss / denom,
        "policy_loss": sum_policy_loss / denom,
        "value_loss": sum_value_loss / denom,
        "policy_top1": 100.0 * sum_top1 / denom,
        "policy_top5": 100.0 * sum_top5 / denom,
        "value_mae": sum_val_ae / denom,
    }


def train(
    model: nn.Module,
    loaders: dict[str, Any],
    args,
    device: torch.device,
    mlflow_module=None,
) -> dict[str, Any]:
    """Run the full training loop with checkpointing, resume support, and optional MLflow logging."""
    model = model.to(device)

    amp_enabled = bool(args.amp and device.type == "cuda")
    if amp_enabled and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16

    scaler = torch.amp.GradScaler(
        device.type,
        enabled=(amp_enabled and amp_dtype == torch.float16),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_model.pt"
    last_path = out_dir / "last_model.pt"

    start_epoch = 1
    best_val_loss = float("inf")
    saved_scheduler_state: dict[str, Any] | None = None

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        ckpt_best = float(
            ckpt.get(
                "best_val_loss",
                ckpt.get("metrics", {}).get("val_total_loss", float("inf")),
            )
        )
        best_val_loss = ckpt_best
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location=device, weights_only=True)
            existing_best = float(
                best_ckpt.get("metrics", {}).get("val_total_loss", float("inf"))
            )
            best_val_loss = min(best_val_loss, existing_best)
        saved_scheduler_state = ckpt.get("scheduler_state_dict")
        print(
            f"[RESUME] Loaded {args.resume} -> resuming from epoch {start_epoch} "
            f"(best val loss: {best_val_loss:.4f})"
        )

    if args.compile and hasattr(torch, "compile") and device.type == "cuda":
        print("[INFO] Enabling torch.compile (the first epoch may take slightly longer)...")
        model = torch.compile(model)

    if saved_scheduler_state is not None:
        total_steps = max(1, len(loaders["train"]) * max(1, args.epochs))
        scheduler = build_warmup_cosine_scheduler(
            optimizer=optimizer,
            total_steps=total_steps,
            warmup_ratio=0.05,
            min_lr_ratio=0.01,
        )
        scheduler.load_state_dict(saved_scheduler_state)
    else:
        if args.resume:
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        remaining_epochs = max(1, args.epochs - start_epoch + 1)
        total_steps = max(1, len(loaders["train"]) * remaining_epochs)
        scheduler = build_warmup_cosine_scheduler(
            optimizer=optimizer,
            total_steps=total_steps,
            warmup_ratio=0.05,
            min_lr_ratio=0.01,
        )

    print("=" * 92)
    print(
        f"AMP: {amp_enabled} ({amp_dtype if amp_enabled else 'fp32'}) | "
        f"Train batches/epoch: {len(loaders['train'])} | Val batches: {len(loaders['val'])}"
    )
    print("=" * 92)
    print(
        f"{'Ep':>3s} | {'TrLoss':>7s} | {'TrTop1':>6s} | {'TrMAE':>6s} || "
        f"{'VaLoss':>7s} | {'VaTop1':>6s} | {'VaTop5':>6s} | {'VaMAE':>6s} | "
        f"{'LR':>8s} | {'Time':>6s}"
    )
    print("-" * 92)

    history: list[dict[str, float]] = []
    t_total = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(
            model=model,
            dataloader=loaders["train"],
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            value_weight=args.value_weight,
            grad_clip=args.grad_clip,
            epoch=epoch,
            total_epochs=args.epochs,
        )
        va = validate(
            model=model,
            dataloader=loaders["val"],
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            value_weight=args.value_weight,
        )

        epoch_sec = time.time() - t0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        metrics = {
            "train_total_loss": tr["total_loss"],
            "train_policy_loss": tr["policy_loss"],
            "train_value_loss": tr["value_loss"],
            "train_policy_top1": tr["policy_top1"],
            "train_policy_top5": tr["policy_top5"],
            "train_value_mae": tr["value_mae"],
            "val_total_loss": va["total_loss"],
            "val_policy_loss": va["policy_loss"],
            "val_value_loss": va["value_loss"],
            "val_policy_top1": va["policy_top1"],
            "val_policy_top5": va["policy_top5"],
            "val_value_mae": va["value_mae"],
            "lr": cur_lr,
            "epoch_sec": epoch_sec,
        }
        history.append(metrics)

        if mlflow_module is not None:
            mlflow_module.log_metrics(metrics, step=epoch)

        is_best = va["total_loss"] < best_val_loss
        if is_best:
            best_val_loss = va["total_loss"]
            save_checkpoint(
                best_path, model, epoch=epoch, metrics=metrics, optimizer=None
            )

        save_checkpoint(
            last_path,
            model,
            epoch=epoch,
            metrics=metrics,
            optimizer=optimizer,
            extra={
                "best_val_loss": float(best_val_loss),
                "scheduler_state_dict": scheduler.state_dict(),
            },
        )

        star = " *" if is_best else ""
        print(
            f"{epoch:3d} | {tr['total_loss']:7.4f} | {tr['policy_top1']:5.2f}% | {tr['value_mae']:6.4f} || "
            f"{va['total_loss']:7.4f} | {va['policy_top1']:5.2f}% | {va['policy_top5']:5.2f}% | "
            f"{va['value_mae']:6.4f} | {cur_lr:8.2e} | {epoch_sec:5.1f}s{star}"
        )

    total_min = (time.time() - t_total) / 60.0
    print("=" * 92)
    print(f"[OK] Training finished ({total_min:.2f} min) | Best val_loss: {best_val_loss:.4f}")
    print(f"[OK] Best checkpoint saved to: {best_path}")

    return {
        "best_val_loss": best_val_loss,
        "best_path": str(best_path),
        "history": history,
    }
