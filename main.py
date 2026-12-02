from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch

from src.dataset import create_dataloaders
from src.model import build_model
from src.train import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NeuralChess SE-ResNet (Policy + Value) Training Pipeline"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Directory containing prepared .npy dataset files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints",
        help="Output directory for saved checkpoints",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=1024, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate (AdamW)")
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4, help="AdamW weight decay"
    )
    parser.add_argument(
        "--value-weight",
        type=float,
        default=1.5,
        help="Weight multiplier for value MSE loss",
    )
    parser.add_argument(
        "--grad-clip", type=float, default=1.0, help="Gradient clipping L2 norm threshold"
    )
    parser.add_argument(
        "--num-blocks", type=int, default=10, help="Number of SE-ResNet residual blocks"
    )
    parser.add_argument(
        "--channels", type=int, default=128, help="Residual tower channel width"
    )
    parser.add_argument(
        "--se-reduction", type=int, default=4, help="Squeeze-and-Excitation reduction ratio"
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable mixed precision training (bf16/fp16) on CUDA",
    )
    parser.add_argument(
        "--channels-last",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use NHWC (channels_last) memory format for faster CUDA Tensor Core convolutions",
    )
    parser.add_argument(
        "--preload-gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preload compact dataset directly into GPU VRAM when sufficient memory is free",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile on CUDA (recommended on L4/A100/H100 GPUs)",
    )
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune"],
        help="torch.compile optimization mode",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a last_model.pt checkpoint to resume training from",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # MLflow experiment tracking options
    parser.add_argument(
        "--mlflow-uri",
        type=str,
        default="sqlite:///mlflow.db",
        help="MLflow tracking URI",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="chess-seresnet",
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--run-name", type=str, default=None, help="Optional MLflow run name"
    )
    parser.add_argument(
        "--no-mlflow", action="store_true", help="Disable MLflow experiment logging"
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _start_or_resume_mlflow_run(
    mlflow,
    args: argparse.Namespace,
    loaders: dict,
    device: torch.device,
) -> bool:
    """Start a fresh MLflow run or seamlessly reopen the previous run on --resume.

    Returns True if an MLflow run is active, or False if MLflow tracking fell back to disabled.
    """
    # Avoid pooled stale SQLite file descriptors across notebook cell re-runs
    os.environ.setdefault("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")

    # Close any dangling run left open by an interrupted notebook cell in the same kernel
    while mlflow.active_run() is not None:
        mlflow.end_run()

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(args.experiment_name)

    resumed_run_id: str | None = None
    if args.resume and os.path.exists(args.resume):
        ckpt_meta = torch.load(args.resume, map_location="cpu", weights_only=True)
        saved_id = ckpt_meta.get("mlflow_run_id")
        if isinstance(saved_id, str) and saved_id:
            try:
                mlflow.get_run(saved_id)
                resumed_run_id = saved_id
            except Exception:
                resumed_run_id = None

    if resumed_run_id is not None:
        try:
            mlflow.start_run(run_id=resumed_run_id)
            print(f"[MLFLOW] Resuming existing MLflow run: {resumed_run_id}")
            return True
        except Exception as exc:
            print(
                f"[MLFLOW WARN] Could not reopen run {resumed_run_id} ({exc}); "
                "starting a linked continuation run instead."
            )
            while mlflow.active_run() is not None:
                mlflow.end_run()

    run_name = args.run_name or f"seresnet-{args.num_blocks}x{args.channels}"
    try:
        if "MLFLOW_RUN_ID" in os.environ:
            mlflow.start_run()
        else:
            mlflow.start_run(run_name=run_name)

        if resumed_run_id is not None:
            mlflow.set_tag("resumed_from_run_id", resumed_run_id)

        mlflow.log_params(
            {
                "data_dir": args.data_dir,
                "train_samples": loaders["info"]["train_samples"],
                "val_samples": loaders["info"]["val_samples"],
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "value_weight": args.value_weight,
                "num_blocks": args.num_blocks,
                "channels": args.channels,
                "se_reduction": args.se_reduction,
                "amp": args.amp,
                "channels_last": args.channels_last,
                "preload_gpu": loaders["info"]["preloaded_gpu"],
                "compile": args.compile,
                "compile_mode": args.compile_mode if args.compile else "none",
                "device": str(device),
                "gpu_name": (
                    torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
                ),
            }
        )
        return True
    except Exception as exc:
        print(
            f"[MLFLOW WARN] MLflow database unavailable ({exc}); "
            "continuing training without MLflow tracking."
        )
        while mlflow.active_run() is not None:
            mlflow.end_run()
        return False


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Enable TF32 matmul acceleration on Ampere/Ada+ CUDA GPUs
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 65)
    print("NeuralChess — SE-ResNet (Policy + Value) Training Pipeline")
    print("=" * 65)
    print(f"Data dir       : {args.data_dir}")
    print(f"Output dir     : {args.output_dir}")
    print(f"Model          : {args.num_blocks} blocks x {args.channels} channels")
    print(f"Epochs / Batch : {args.epochs} / {args.batch_size}")
    print(f"LR / ValWeight : {args.lr} / {args.value_weight}")
    print(f"Device         : {device}")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU            : {gpu_name} ({gpu_gb:.1f} GB)")
    print("=" * 65)

    loaders = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        pin_memory=(device.type == "cuda"),
        seed=args.seed,
        preload_device=(device if (args.preload_gpu and device.type == "cuda") else None),
    )
    print(
        f"[DATA] Train: {loaders['info']['train_samples']:,} | "
        f"Val: {loaders['info']['val_samples']:,} | "
        f"GPU preload: {loaders['info']['preloaded_gpu']}"
    )

    model = build_model(
        num_blocks=args.num_blocks,
        channels=args.channels,
        se_reduction=args.se_reduction,
    )

    mlflow_mod = None
    if not args.no_mlflow:
        os.environ.setdefault("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
        import mlflow

        if _start_or_resume_mlflow_run(mlflow, args, loaders, device):
            mlflow_mod = mlflow

    try:
        results = train(
            model=model,
            loaders=loaders,
            args=args,
            device=device,
            mlflow_module=mlflow_mod,
        )
        if mlflow_mod is not None:
            mlflow_mod.log_metric("best_val_total_loss", results["best_val_loss"])
    finally:
        if mlflow_mod is not None:
            mlflow_mod.end_run()


if __name__ == "__main__":
    main()
