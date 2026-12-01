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
        "--compile",
        action="store_true",
        help="Enable torch.compile on CUDA (recommended on L4/A100 GPUs)",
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


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Enable TF32 matmul acceleration on Ampere/Ada+ CUDA GPUs
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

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
    )
    print(
        f"[DATA] Train: {loaders['info']['train_samples']:,} | "
        f"Val: {loaders['info']['val_samples']:,}"
    )

    model = build_model(
        num_blocks=args.num_blocks,
        channels=args.channels,
        se_reduction=args.se_reduction,
    )

    mlflow_mod = None
    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment(args.experiment_name)
        run_name = args.run_name or f"seresnet-{args.num_blocks}x{args.channels}"
        if "MLFLOW_RUN_ID" in os.environ:
            mlflow.start_run()
        else:
            mlflow.start_run(run_name=run_name)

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
                "device": str(device),
                "gpu_name": (
                    torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
                ),
            }
        )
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
