import chess
import torch

from src.mcts import MCTSConfig, MCTSEngine
from src.model import ChessResNet


def _tiny_engine(simulations: int = 80) -> MCTSEngine:
    torch.manual_seed(0)
    model = ChessResNet(num_blocks=1, channels=16)
    model.eval()
    cfg = MCTSConfig(simulations=simulations, batch_size=8, use_amp=False)
    return MCTSEngine(model=model, device=torch.device("cpu"), config=cfg)


def test_mcts_finds_mate_in_one_white():
    # Classic back-rank mate in one: 6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1 -> Rd8#
    board = chess.Board("6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1")
    engine = _tiny_engine(simulations=120)
    res = engine.search(board)

    assert res.best_move == chess.Move.from_uci("d1d8")
    assert res.value == 1.0
    assert res.pv[0] == res.best_move
    assert res.top_moves[0]["uci"] == res.best_move.uci()


def test_mcts_finds_mate_in_one_black():
    # Black back-rank mate in one: 3r2k1/8/8/8/8/8/5PPP/6K1 b - - 0 1 -> Rd1#
    board = chess.Board("3r2k1/8/8/8/8/8/5PPP/6K1 b - - 0 1")
    engine = _tiny_engine(simulations=120)
    res = engine.search(board)

    assert res.best_move == chess.Move.from_uci("d8d1")
    assert res.value == 1.0
    assert res.pv[0] == res.best_move
    assert res.top_moves[0]["uci"] == res.best_move.uci()


def test_mcts_returns_legal_move_and_tree_reuse():
    board = chess.Board()
    engine = _tiny_engine(simulations=40)
    res1 = engine.search(board)

    assert res1.best_move in board.legal_moves
    assert len(res1.top_moves) >= 1
    assert res1.nodes == 40
    assert res1.pv[0] == res1.best_move
    assert res1.top_moves[0]["uci"] == res1.best_move.uci()

    # Apply the move and advance the search root
    board.push(res1.best_move)
    engine.advance_root(res1.best_move, board)
    assert engine._root is not None
    prev_visits = engine._root.visits

    res2 = engine.search(board, simulations=30)
    assert res2.best_move in board.legal_moves
    assert res2.pv[0] == res2.best_move
    assert res2.top_moves[0]["uci"] == res2.best_move.uci()
    assert engine._root.visits >= prev_visits + 30


def test_mcts_pv_and_top_moves_match_best_move_at_low_simulations():
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")

    for sims in (8, 16, 24):
        engine = _tiny_engine(simulations=sims)
        res = engine.search(board, simulations=sims)
        assert res.pv[0] == res.best_move
        assert res.top_moves[0]["uci"] == res.best_move.uci()
