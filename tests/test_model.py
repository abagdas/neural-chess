from pathlib import Path

import chess
import torch

from src.encoding import NUM_INPUT_CHANNELS, POLICY_SIZE
from src.model import ChessResNet, load_checkpoint, save_checkpoint


def test_model_forward_shapes_and_value_bounds():
    model = ChessResNet(num_blocks=2, channels=32)
    model.eval()
    x = torch.randn(4, NUM_INPUT_CHANNELS, 8, 8)
    policy_logits, value = model(x)

    assert policy_logits.shape == (4, POLICY_SIZE)
    assert value.shape == (4,)
    assert torch.all(value >= -1.0) and torch.all(value <= 1.0)


def test_predict_batch_only_returns_legal_moves_summing_to_one():
    model = ChessResNet(num_blocks=2, channels=32)
    model.eval()
    device = torch.device("cpu")
    boards = [
        chess.Board(),
        chess.Board("r3k2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R3K2R b KQkq - 4 5"),
    ]
    priors_list, values_list = model.predict_batch(boards, device=device, use_amp=False)

    assert len(priors_list) == 2
    assert len(values_list) == 2

    for board, priors, val in zip(boards, priors_list, values_list):
        legal_set = set(board.legal_moves)
        assert set(priors.keys()) == legal_set
        assert abs(sum(priors.values()) - 1.0) < 1e-5
        assert all(p > 0.0 for p in priors.values())
        assert -1.0 <= val <= 1.0


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path):
    model = ChessResNet(num_blocks=2, channels=32, se_reduction=4)
    model.eval()
    ckpt_path = tmp_path / "test_ckpt.pt"
    save_checkpoint(
        ckpt_path,
        model,
        epoch=3,
        metrics={"val_total_loss": 1.23},
        extra={"best_val_loss": 1.11},
    )

    loaded, ckpt = load_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert ckpt["epoch"] == 3
    assert ckpt["best_val_loss"] == 1.11
    assert loaded.config == model.config

    x = torch.randn(2, NUM_INPUT_CHANNELS, 8, 8)
    with torch.inference_mode():
        p1, v1 = model(x)
        p2, v2 = loaded(x)
    assert torch.allclose(p1, p2, atol=1e-6)
    assert torch.allclose(v1, v2, atol=1e-6)
