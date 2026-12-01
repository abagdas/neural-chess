from pathlib import Path

import chess
import torch

from src.model import ChessResNet, save_checkpoint
from src.uci import UCIEngine


def _make_uci(tmp_path: Path, simulations: int = 16) -> tuple[UCIEngine, list[str]]:
    torch.manual_seed(0)
    model = ChessResNet(num_blocks=1, channels=16)
    ckpt_path = tmp_path / "tiny.pt"
    save_checkpoint(ckpt_path, model, epoch=1)

    uci = UCIEngine(
        checkpoint_path=str(ckpt_path),
        device_arg="cpu",
        simulations=simulations,
        batch_size=8,
    )
    outputs: list[str] = []
    uci._send = outputs.append  # type: ignore[method-assign]
    return uci, outputs


def test_uci_handshake_and_setoption_validation(tmp_path: Path):
    uci, out = _make_uci(tmp_path, simulations=32)

    uci.handle_uci()
    assert out[-1] == "uciok"
    assert any("option name Simulations" in line for line in out)

    uci.handle_setoption(["setoption", "name", "Simulations", "value", "64"])
    uci.handle_setoption(["setoption", "name", "BatchSize", "value", "12"])
    uci.handle_setoption(["setoption", "name", "Cpuct", "value", "2.0"])
    assert uci.config.simulations == 64
    assert uci.config.batch_size == 12
    assert uci.config.c_puct == 2.0

    # Malformed values should be safely ignored without crashing
    uci.handle_setoption(["setoption", "name", "Simulations", "value", "not-an-int"])
    uci.handle_setoption(["setoption", "name", "Cpuct", "value", "bad-float"])
    assert uci.config.simulations == 64
    assert uci.config.c_puct == 2.0


def test_uci_position_fen_to_startpos_does_not_corrupt_board(tmp_path: Path):
    uci, _ = _make_uci(tmp_path)
    uci._ensure_loaded()

    # Start from a custom FEN with a single move
    custom_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    uci.handle_position(
        ["position", "fen", *custom_fen.split(), "moves", "e7e5"]
    )
    assert uci.board.piece_at(chess.E5) is not None

    # Switch to startpos with overlapping suffix move without sending ucinewgame
    uci.handle_position(["position", "startpos", "moves", "e2e4", "e7e5"])

    expected = chess.Board()
    expected.push_uci("e2e4")
    expected.push_uci("e7e5")
    assert uci.board.fen() == expected.fen()


def test_uci_go_pv_matches_bestmove(tmp_path: Path):
    uci, out = _make_uci(tmp_path, simulations=16)
    uci.handle_position(["position", "startpos", "moves", "e2e4", "e7e5"])
    uci.handle_go(["go", "nodes", "16"])

    info_lines = [line for line in out if line.startswith("info ")]
    bestmove_lines = [line for line in out if line.startswith("bestmove ")]
    assert len(info_lines) == 1
    assert len(bestmove_lines) == 1

    best_uci = bestmove_lines[0].split()[1]
    pv_tokens = info_lines[0].split(" pv ")[1].split()
    assert pv_tokens[0] == best_uci
    assert chess.Move.from_uci(best_uci) in uci.board.legal_moves
