from __future__ import annotations

import importlib.util
import math
import time
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from src.encoding import unpack_batch_to_tensor
from src.model import save_checkpoint, supports_native_bf16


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute losses and batch metric tensors without forcing CPU-GPU synchronization."""
    policy_loss = F.cross_entropy(policy_logits, policy_target)
    value_loss = F.mse_loss(value_pred, value_target)
    total_loss = policy_loss + value_weight * value_loss

    with torch.no_grad():
        top5 = policy_logits.topk(5, dim=1).indices
        top1_correct = (top5[:, 0] == policy_target).sum()
        top5_correct = (top5 == policy_target.unsqueeze(1)).any(dim=1).sum()
        val_abs_err = (value_pred.float() - value_target.float()).abs().sum()

    return (
        total_loss,
        policy_loss.detach(),
        value_loss.detach(),
        top1_correct,
        top5_correct,
        val_abs_err,
    )


def _build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """Create AdamW with CUDA fused kernel enabled when supported."""
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                fused=True,
            )
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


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
    channels_last: bool = False,
    show_progress: bool = True,
) -> dict[str, float]:
    model.train()

    # Accumulate metrics on device to avoid 6 CPU-GPU sync stalls per mini-batch
    sum_total_loss = torch.zeros((), dtype=torch.float64, device=device)
    sum_policy_loss = torch.zeros((), dtype=torch.float64, device=device)
    sum_value_loss = torch.zeros((), dtype=torch.float64, device=device)
    sum_top1 = torch.zeros((), dtype=torch.int64, device=device)
    sum_top5 = torch.zeros((), dtype=torch.int64, device=device)
    sum_val_ae = torch.zeros((), dtype=torch.float64, device=device)
    total_samples = 0

    num_batches = len(dataloader)
    log_every = max(1, min(50, num_batches // 5)) if num_batches > 0 else 1

    pbar = tqdm(
        dataloader,
        desc=f"Epoch {epoch:02d}/{total_epochs:02d} [train]",
        leave=False,
        mininterval=0.5,
        disable=not show_progress,
    )

    for step_idx, (pieces, meta, policy_target, value_target) in enumerate(pbar, start=1):
        bsz = int(policy_target.shape[0])
        if pieces.device != device:
            pieces = pieces.to(device, non_blocking=True)
            meta = meta.to(device, non_blocking=True)
            policy_target = policy_target.to(device, non_blocking=True)
            value_target = value_target.to(device, non_blocking=True)

        # Unpack compact (B, 64) + (B, 2) tensors into (B, 18, 8, 8) directly on device
        x = unpack_batch_to_tensor(pieces, meta)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)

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

        with torch.no_grad():
            sum_total_loss += loss.detach().to(torch.float64) * bsz
            sum_policy_loss += p_loss.to(torch.float64) * bsz
            sum_value_loss += v_loss.to(torch.float64) * bsz
            sum_top1 += top1_c
            sum_top5 += top5_c
            sum_val_ae += val_ae.to(torch.float64)
            total_samples += bsz

        if show_progress and (step_idx % log_every == 0 or step_idx == num_batches):
            pbar.set_postfix(
                loss=f"{sum_total_loss.item() / total_samples:.3f}",
                top1=f"{100.0 * sum_top1.item() / total_samples:.1f}%",
                mae=f"{sum_val_ae.item() / total_samples:.3f}",
            )

    denom = max(1, total_samples)
    return {
        "total_loss": float(sum_total_loss.item()) / denom,
        "policy_loss": float(sum_policy_loss.item()) / denom,
        "value_loss": float(sum_value_loss.item()) / denom,
        "policy_top1": 100.0 * float(sum_top1.item()) / denom,
        "policy_top5": 100.0 * float(sum_top5.item()) / denom,
        "value_mae": float(sum_val_ae.item()) / denom,
    }


@torch.inference_mode()
def validate(
    model: nn.Module,
    dataloader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    value_weight: float,
    channels_last: bool = False,
) -> dict[str, float]:
    model.eval()

    sum_total_loss = torch.zeros((), dtype=torch.float64, device=device)
    sum_policy_loss = torch.zeros((), dtype=torch.float64, device=device)
    sum_value_loss = torch.zeros((), dtype=torch.float64, device=device)
    sum_top1 = torch.zeros((), dtype=torch.int64, device=device)
    sum_top5 = torch.zeros((), dtype=torch.int64, device=device)
    sum_val_ae = torch.zeros((), dtype=torch.float64, device=device)
    total_samples = 0

    for pieces, meta, policy_target, value_target in dataloader:
        bsz = int(policy_target.shape[0])
        if pieces.device != device:
            pieces = pieces.to(device, non_blocking=True)
            meta = meta.to(device, non_blocking=True)
            policy_target = policy_target.to(device, non_blocking=True)
            value_target = value_target.to(device, non_blocking=True)

        x = unpack_batch_to_tensor(pieces, meta)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)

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

        sum_total_loss += loss.detach().to(torch.float64) * bsz
        sum_policy_loss += p_loss.to(torch.float64) * bsz
        sum_value_loss += v_loss.to(torch.float64) * bsz
        sum_top1 += top1_c
        sum_top5 += top5_c
        sum_val_ae += val_ae.to(torch.float64)
        total_samples += bsz

    denom = max(1, total_samples)
    return {
        "total_loss": float(sum_total_loss.item()) / denom,
        "policy_loss": float(sum_policy_loss.item()) / denom,
        "value_loss": float(sum_value_loss.item()) / denom,
        "policy_top1": 100.0 * float(sum_top1.item()) / denom,
        "policy_top5": 100.0 * float(sum_top5.item()) / denom,
        "value_mae": float(sum_val_ae.item()) / denom,
    }


def train(
    model: nn.Module,
    loaders: dict[str, Any],
    args,
    device: torch.device,
    mlflow_module=None,
    epoch_callback: Callable[[int, dict[str, float], bool], None] | None = None,
) -> dict[str, Any]:
    """Run the full training loop with checkpointing, resume support, GPU optimizations, and MLflow logging."""
    use_channels_last = bool(getattr(args, "channels_last", device.type == "cuda")) and (
        device.type == "cuda"
    )
    compile_mode = str(getattr(args, "compile_mode", "default"))
    show_progress = bool(getattr(args, "show_progress", True))

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    model = model.to(device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    amp_enabled = bool(args.amp and device.type == "cuda")
    if amp_enabled and supports_native_bf16():
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16

    scaler = torch.amp.GradScaler(
        device.type,
        enabled=(amp_enabled and amp_dtype == torch.float16),
    )

    optimizer = _build_optimizer(
        model=model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_model.pt"
    last_path = out_dir / "last_model.pt"

    start_epoch = 1
    best_val_loss = float("inf")
    saved_scheduler_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        if use_channels_last:
            model = model.to(memory_format=torch.channels_last)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler.is_enabled() and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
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
        if isinstance(ckpt.get("history"), list):
            history = list(ckpt["history"])
        print(
            f"[RESUME] Loaded {args.resume} -> resuming from epoch {start_epoch} "
            f"(best val loss: {best_val_loss:.4f})"
        )

    compiled = False
    if args.compile and hasattr(torch, "compile") and device.type == "cuda":
        has_triton = importlib.util.find_spec("triton") is not None
        if has_triton:
            print(
                f"[INFO] Enabling torch.compile (mode={compile_mode}); "
                "the first epoch includes compilation warmup..."
            )
            model = torch.compile(model, mode=compile_mode)
            compiled = True
        else:
            print(
                "[WARN] --compile requested, but Triton is not installed in this environment; "
                "falling back to eager CUDA mode."
            )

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

    active_mlflow_run_id: str | None = None
    if mlflow_module is not None:
        active_run = mlflow_module.active_run()
        if active_run is not None:
            active_mlflow_run_id = active_run.info.run_id

    preloaded_gpu = bool(loaders.get("info", {}).get("preloaded_gpu", False))
    fused_opt = bool(optimizer.defaults.get("fused", False))

    print("=" * 98)
    print(
        f"AMP: {amp_enabled} ({amp_dtype if amp_enabled else 'fp32'}) | "
        f"NHWC: {use_channels_last} | FusedAdamW: {fused_opt} | "
        f"GPU-Preload: {preloaded_gpu} | Compile: {compiled}"
    )
    print(
        f"Train batches/epoch: {len(loaders['train'])} | Val batches: {len(loaders['val'])}"
    )
    print("=" * 98)
    print(
        f"{'Ep':>3s} | {'TrLoss':>7s} | {'TrTop1':>6s} | {'TrMAE':>6s} || "
        f"{'VaLoss':>7s} | {'VaTop1':>6s} | {'VaTop5':>6s} | {'VaMAE':>6s} | "
        f"{'LR':>8s} | {'Time':>6s}"
    )
    print("-" * 98)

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
            channels_last=use_channels_last,
            show_progress=show_progress,
        )
        va = validate(
            model=model,
            dataloader=loaders["val"],
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            value_weight=args.value_weight,
            channels_last=use_channels_last,
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_sec = time.time() - t0
        cur_lr = float(optimizer.param_groups[0]["lr"])
        train_samples = int(loaders.get("info", {}).get("train_samples", 0))
        pos_per_sec = train_samples / max(epoch_sec, 1e-6)

        metrics = {
            "epoch": float(epoch),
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
            "pos_per_sec": pos_per_sec,
        }
        history.append(metrics)

        if mlflow_module is not None:
            mlflow_metrics = {k: v for k, v in metrics.items() if k != "epoch"}
            mlflow_module.log_metrics(mlflow_metrics, step=epoch)

        is_best = va["total_loss"] < best_val_loss
        if is_best:
            best_val_loss = va["total_loss"]
            save_checkpoint(
                best_path, model, epoch=epoch, metrics=metrics, optimizer=None
            )

        extra_state: dict[str, Any] = {
            "best_val_loss": float(best_val_loss),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
        }
        if scaler.is_enabled():
            extra_state["scaler_state_dict"] = scaler.state_dict()
        if active_mlflow_run_id is not None:
            extra_state["mlflow_run_id"] = active_mlflow_run_id

        save_checkpoint(
            last_path,
            model,
            epoch=epoch,
            metrics=metrics,
            optimizer=optimizer,
            extra=extra_state,
        )

        star = " *" if is_best else ""
        print(
            f"{epoch:3d} | {tr['total_loss']:7.4f} | {tr['policy_top1']:5.2f}% | {tr['value_mae']:6.4f} || "
            f"{va['total_loss']:7.4f} | {va['policy_top1']:5.2f}% | {va['policy_top5']:5.2f}% | "
            f"{va['value_mae']:6.4f} | {cur_lr:8.2e} | {epoch_sec:5.1f}s{star}"
        )

        if epoch_callback is not None:
            epoch_callback(epoch, metrics, is_best)

    total_min = (time.time() - t_total) / 60.0
    print("=" * 98)
    print(
        f"[OK] Training finished ({total_min:.2f} min) | Best val_loss: {best_val_loss:.4f}"
    )
    print(f"[OK] Best checkpoint saved to: {best_path}")

    return {
        "best_val_loss": best_val_loss,
        "best_path": str(best_path),
        "last_path": str(last_path),
        "history": history,
        "mlflow_run_id": active_mlflow_run_id,
    }
