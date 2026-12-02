from argparse import Namespace
from pathlib import Path
import warnings

import chess
import mlflow
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from main import _start_or_resume_mlflow_run
from src.dataset import create_dataloaders
from src.encoding import board_to_compact, move_to_index
from src.model import ChessResNet, load_checkpoint, save_checkpoint, supports_native_bf16
from src.prepare_data import (
    pick_best_pv,
    prepare_dataset_from_parquets,
    process_fen_group,
)
from src.train import train


def _write_tiny_dataset(data_dir: Path, n_train: int = 12, n_val: int = 4) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    board = chess.Board()
    p64, flags, ep_sq = board_to_compact(board)
    move_idx = move_to_index(chess.Move.from_uci("e2e4"), board.turn)

    for split, count in (("train", n_train), ("val", n_val)):
        pieces = np.repeat(p64[None, :], count, axis=0)
        meta = np.repeat(np.array([[flags, ep_sq]], dtype=np.uint8), count, axis=0)
        policy = np.full((count,), move_idx, dtype=np.uint16)
        value = np.full((count,), 0.1, dtype=np.float16)

        np.save(data_dir / f"{split}_pieces.npy", pieces)
        np.save(data_dir / f"{split}_meta.npy", meta)
        np.save(data_dir / f"{split}_policy.npy", policy)
        np.save(data_dir / f"{split}_value.npy", value)


def test_prepare_data_pick_best_pv_and_deduplication():
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    rows = [
        ("e7e5 g1f3", 16, 20, None),   # Below min_depth
        ("c7c5 g1f3", 22, 45, None),   # Worse for Black than cp=15
        ("e7e5 g1f3", 22, 15, None),   # Best for Black at depth 22
    ]

    picked = pick_best_pv(rows, turn=chess.BLACK, min_depth=18)
    assert picked == ("e7e5 g1f3", 15, None)

    seen: set[int] = set()
    first = process_fen_group(fen, rows, min_depth=18, seen_hashes=seen)
    assert first is not None
    _, _, _, move_idx, val = first
    assert move_idx == move_to_index(chess.Move.from_uci("e7e5"), chess.BLACK)
    assert val < 0.0  # Positive White cp maps to negative Black STM value

    # Duplicate FEN must be rejected
    second = process_fen_group(fen, rows, min_depth=18, seen_hashes=seen)
    assert second is None


def test_prepare_dataset_multi_shard_deduplicates_across_shards(tmp_path: Path):
    # Create two synthetic Parquet shards with one overlapping FEN across shards
    b1 = chess.Board()
    b2 = chess.Board()
    b2.push_uci("e2e4")
    b3 = chess.Board()
    b3.push_uci("d2d4")

    shard0 = tmp_path / "shard0.parquet"
    shard1 = tmp_path / "shard1.parquet"

    t0 = pa.table(
        {
            "fen": [b1.fen(), b2.fen()],
            "line": ["e2e4 e7e5", "e7e5 g1f3"],
            "depth": [20, 20],
            "cp": [30, 20],
            "mate": [None, None],
        }
    )
    t1 = pa.table(
        {
            "fen": [b2.fen(), b3.fen()],  # b2 overlaps with shard0
            "line": ["e7e5 g1f3", "d7d5 c2c4"],
            "depth": [20, 22],
            "cp": [20, 25],
            "mate": [None, None],
        }
    )
    pq.write_table(t0, shard0)
    pq.write_table(t1, shard1)

    out_dir = tmp_path / "prepared"
    meta = prepare_dataset_from_parquets(
        parquet_paths=[shard0, shard1],
        source_label="synthetic_multi_shard",
        output_dir=out_dir,
        num_positions=10,
        min_depth=18,
        val_ratio=0.34,
        seed=7,
        min_valid_positions=2,
    )
    assert meta["num_shards"] == 2
    assert meta["total_positions"] == 3  # Duplicate b2 across shards removed
    assert meta["train_positions"] + meta["val_positions"] == 3


def test_dataloader_handles_dataset_smaller_than_batch_size(tmp_path: Path):
    data_dir = tmp_path / "tiny_data"
    _write_tiny_dataset(data_dir, n_train=12, n_val=4)

    loaders = create_dataloaders(data_dir, batch_size=32, pin_memory=False)
    assert len(loaders["train"]) == 1
    batches = list(loaders["train"])
    assert len(batches) == 1
    assert batches[0][0].shape == (12, 64)
    assert batches[0][2].dtype == torch.long
    assert batches[0][3].dtype == torch.float32


def test_train_and_resume_preserves_best_checkpoint_without_cpu_scaler_warning(
    tmp_path: Path,
):
    data_dir = tmp_path / "tiny_data"
    out_dir = tmp_path / "ckpts"
    _write_tiny_dataset(data_dir, n_train=16, n_val=4)

    loaders = create_dataloaders(data_dir, batch_size=8, pin_memory=False, seed=0)
    torch.manual_seed(0)
    model = ChessResNet(num_blocks=1, channels=16)

    args = Namespace(
        output_dir=str(out_dir),
        epochs=1,
        lr=1e-3,
        weight_decay=1e-4,
        value_weight=1.5,
        grad_clip=1.0,
        amp=True,
        compile=False,
        resume=None,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res1 = train(model, loaders, args, device=torch.device("cpu"))

    scaler_warnings = [
        w
        for w in caught
        if "GradScaler" in str(w.message) or "CUDA is not available" in str(w.message)
    ]
    assert not scaler_warnings
    assert (out_dir / "best_model.pt").exists()
    assert (out_dir / "last_model.pt").exists()

    last_ckpt = torch.load(out_dir / "last_model.pt", map_location="cpu", weights_only=True)
    assert "best_val_loss" in last_ckpt
    assert "scheduler_state_dict" in last_ckpt
    assert res1["best_val_loss"] == last_ckpt["best_val_loss"]

    # Simulate an existing superior best_model.pt and verify resume does not overwrite it
    save_checkpoint(
        out_dir / "best_model.pt",
        model,
        epoch=1,
        metrics={"val_total_loss": 0.0001},
    )
    args_resume = Namespace(
        **{**vars(args), "epochs": 2, "resume": str(out_dir / "last_model.pt")}
    )
    res2 = train(
        ChessResNet(num_blocks=1, channels=16),
        loaders,
        args_resume,
        device=torch.device("cpu"),
    )
    assert res2["best_val_loss"] == 0.0001

    preserved_best = torch.load(
        out_dir / "best_model.pt", map_location="cpu", weights_only=True
    )
    assert preserved_best["epoch"] == 1
    assert preserved_best["metrics"]["val_total_loss"] == 0.0001


def test_mlflow_tracking_and_resume_reopens_same_run(tmp_path: Path):
    data_dir = tmp_path / "tiny_data"
    out_dir = tmp_path / "ckpts"
    db_path = tmp_path / "mlflow_test.db"
    mlflow_uri = f"sqlite:///{db_path.as_posix()}"
    _write_tiny_dataset(data_dir, n_train=16, n_val=4)

    loaders = create_dataloaders(data_dir, batch_size=8, pin_memory=False, seed=0)
    device = torch.device("cpu")

    # Run 1: epoch 1 -> logs step 1 and saves mlflow_run_id into last_model.pt
    args1 = Namespace(
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        epochs=1,
        batch_size=8,
        lr=1e-3,
        weight_decay=1e-4,
        value_weight=1.5,
        grad_clip=1.0,
        num_blocks=1,
        channels=16,
        se_reduction=4,
        amp=False,
        channels_last=False,
        preload_gpu=False,
        compile=False,
        compile_mode="default",
        resume=None,
        mlflow_uri=mlflow_uri,
        experiment_name="test-resume-exp",
        run_name="run-continuous",
        show_progress=False,
    )
    _start_or_resume_mlflow_run(mlflow, args1, loaders, device)
    try:
        res1 = train(ChessResNet(num_blocks=1, channels=16), loaders, args1, device, mlflow_module=mlflow)
        run_id_1 = res1["mlflow_run_id"]
    finally:
        mlflow.end_run()

    assert run_id_1 is not None

    # Run 2: simulate an interrupted notebook cell leaving an active run dangling in the same kernel
    mlflow.start_run(run_id=run_id_1)
    assert mlflow.active_run() is not None

    # Resume for epoch 2 -> must cleanly close the dangling run and reopen the exact same MLflow run_id
    args2 = Namespace(**{**vars(args1), "epochs": 2, "resume": str(out_dir / "last_model.pt")})
    _start_or_resume_mlflow_run(mlflow, args2, loaders, device)
    try:
        res2 = train(ChessResNet(num_blocks=1, channels=16), loaders, args2, device, mlflow_module=mlflow)
        run_id_2 = res2["mlflow_run_id"]
    finally:
        mlflow.end_run()

    assert run_id_2 == run_id_1
    assert len(res2["history"]) == 2

    client = mlflow.tracking.MlflowClient(tracking_uri=mlflow_uri)
    metric_hist = client.get_metric_history(run_id_1, "val_total_loss")
    assert [m.step for m in metric_hist] == [1, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_preload_and_channels_last_checkpoint_roundtrip(tmp_path: Path):
    data_dir = tmp_path / "tiny_data"
    out_dir = tmp_path / "ckpts"
    _write_tiny_dataset(data_dir, n_train=16, n_val=4)

    device = torch.device("cuda")
    loaders = create_dataloaders(
        data_dir, batch_size=8, pin_memory=True, seed=0, preload_device=device
    )
    assert loaders["info"]["preloaded_gpu"] is True

    args = Namespace(
        output_dir=str(out_dir),
        epochs=1,
        lr=1e-3,
        weight_decay=1e-4,
        value_weight=1.5,
        grad_clip=1.0,
        amp=True,
        channels_last=True,
        compile=False,
        resume=None,
        show_progress=False,
    )
    train(ChessResNet(num_blocks=1, channels=16), loaders, args, device=device)

    # Verify saved checkpoint reloads cleanly onto CPU in standard NCHW format
    loaded, ckpt = load_checkpoint(out_dir / "best_model.pt", device=torch.device("cpu"))
    assert ckpt["epoch"] == 1
    for tensor in ckpt["model_state_dict"].values():
        assert tensor.is_contiguous()
    priors, val = loaded.predict_board(chess.Board(), device=torch.device("cpu"), use_amp=False)
    assert len(priors) == 20
    assert -1.0 <= val <= 1.0


def test_supports_native_bf16_disables_emulated_bf16_on_turing(monkeypatch):
    # Simulate a Tesla T4 (sm_75) where PyTorch returns True when including_emulation=True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (7, 5))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: including_emulation,
    )
    assert supports_native_bf16() is False

    # Simulate an Ampere/Ada GPU (sm_89, e.g., L4) with true hardware BF16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=0: (8, 9))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: True,
    )
    assert supports_native_bf16() is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_t4_fp16_gradscaler_fused_adamw_and_resume(tmp_path: Path, monkeypatch):
    """Exercise the exact Tesla T4 (sm_75) FP16 + GradScaler + FusedAdamW + NHWC + resume path."""
    monkeypatch.setattr("src.train.supports_native_bf16", lambda: False)
    data_dir = tmp_path / "tiny_data"
    out_dir = tmp_path / "ckpts_fp16"
    _write_tiny_dataset(data_dir, n_train=16, n_val=4)

    device = torch.device("cuda")
    loaders = create_dataloaders(
        data_dir, batch_size=8, pin_memory=True, seed=0, preload_device=device
    )
    args1 = Namespace(
        output_dir=str(out_dir),
        epochs=1,
        lr=1e-3,
        weight_decay=1e-4,
        value_weight=1.5,
        grad_clip=1.0,
        amp=True,
        channels_last=True,
        compile=False,
        resume=None,
        show_progress=False,
    )
    train(ChessResNet(num_blocks=1, channels=16), loaders, args1, device=device)

    last_ckpt = torch.load(out_dir / "last_model.pt", map_location="cpu", weights_only=True)
    assert "scaler_state_dict" in last_ckpt

    args2 = Namespace(**{**vars(args1), "epochs": 2, "resume": str(out_dir / "last_model.pt")})
    res2 = train(ChessResNet(num_blocks=1, channels=16), loaders, args2, device=device)
    assert len(res2["history"]) == 2


def test_mlflow_resume_gracefully_recovers_on_start_run_error(tmp_path: Path, monkeypatch):
    """If reopening an existing MLflow run fails (e.g., readonly DB), training must NOT crash."""
    data_dir = tmp_path / "tiny_data"
    out_dir = tmp_path / "ckpts_mlflow_fallback"
    db_path = tmp_path / "mlflow_fallback.db"
    mlflow_uri = f"sqlite:///{db_path.as_posix()}"
    _write_tiny_dataset(data_dir, n_train=16, n_val=4)

    loaders = create_dataloaders(data_dir, batch_size=8, pin_memory=False, seed=0)
    device = torch.device("cpu")
    args = Namespace(
        data_dir=str(data_dir),
        output_dir=str(out_dir),
        epochs=1,
        batch_size=8,
        lr=1e-3,
        weight_decay=1e-4,
        value_weight=1.5,
        grad_clip=1.0,
        num_blocks=1,
        channels=16,
        se_reduction=4,
        amp=False,
        channels_last=False,
        preload_gpu=False,
        compile=False,
        compile_mode="default",
        resume=None,
        mlflow_uri=mlflow_uri,
        experiment_name="test-fallback-exp",
        run_name="run-fallback",
        show_progress=False,
    )

    assert _start_or_resume_mlflow_run(mlflow, args, loaders, device) is True
    try:
        res1 = train(ChessResNet(num_blocks=1, channels=16), loaders, args, device, mlflow_module=mlflow)
        old_run_id = res1["mlflow_run_id"]
    finally:
        mlflow.end_run()

    # Simulate sqlite3.OperationalError ONLY when trying to reopen old_run_id
    real_start_run = mlflow.start_run

    def flaky_start_run(*a, **kw):
        if kw.get("run_id") == old_run_id:
            raise RuntimeError("attempt to write a readonly database")
        return real_start_run(*a, **kw)

    monkeypatch.setattr(mlflow, "start_run", flaky_start_run)
    args_resume = Namespace(**{**vars(args), "epochs": 2, "resume": str(out_dir / "last_model.pt")})
    assert _start_or_resume_mlflow_run(mlflow, args_resume, loaders, device) is True
    try:
        active = mlflow.active_run()
        assert active is not None
        assert active.info.run_id != old_run_id
        fetched = mlflow.get_run(active.info.run_id)
        assert fetched.data.tags.get("resumed_from_run_id") == old_run_id
    finally:
        mlflow.end_run()
