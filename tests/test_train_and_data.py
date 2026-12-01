from argparse import Namespace
from pathlib import Path
import warnings

import chess
import numpy as np
import torch

from src.dataset import create_dataloaders
from src.encoding import board_to_compact, move_to_index
from src.model import ChessResNet, save_checkpoint
from src.prepare_data import pick_best_pv, process_fen_group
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


def test_dataloader_handles_dataset_smaller_than_batch_size(tmp_path: Path):
    data_dir = tmp_path / "tiny_data"
    _write_tiny_dataset(data_dir, n_train=12, n_val=4)

    loaders = create_dataloaders(data_dir, batch_size=32, pin_memory=False)
    assert len(loaders["train"]) == 1
    batches = list(loaders["train"])
    assert len(batches) == 1
    assert batches[0][0].shape == (12, 64)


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

    scaler_warnings = [w for w in caught if "GradScaler" in str(w.message) or "CUDA is not available" in str(w.message)]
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
    args_resume = Namespace(**{**vars(args), "epochs": 2, "resume": str(out_dir / "last_model.pt")})
    res2 = train(ChessResNet(num_blocks=1, channels=16), loaders, args_resume, device=torch.device("cpu"))
    assert res2["best_val_loss"] == 0.0001

    preserved_best = torch.load(out_dir / "best_model.pt", map_location="cpu", weights_only=True)
    assert preserved_best["epoch"] == 1
    assert preserved_best["metrics"]["val_total_loss"] == 0.0001
