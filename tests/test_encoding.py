import random

import chess
import numpy as np
import torch

from src.encoding import (
    NUM_INPUT_CHANNELS,
    POLICY_SIZE,
    boards_to_compact_batch,
    encode_board,
    eval_to_value,
    index_to_move,
    legal_move_mask,
    move_to_index,
    stm_rank_score,
    unpack_batch_to_tensor,
    value_to_cp,
)


def test_encode_board_shape_and_startpos():
    board = chess.Board()
    arr = encode_board(board)
    assert arr.shape == (NUM_INPUT_CHANNELS, 8, 8)
    assert arr.dtype == np.float32
    # Starting position has 16 friendly and 16 opponent pieces
    assert arr[:6].sum() == 16.0
    assert arr[6:12].sum() == 16.0
    # All 4 castling rights available; no en passant and not in check
    assert arr[12:16].mean() == 1.0
    assert arr[16].sum() == 0.0
    assert arr[17].sum() == 0.0


def test_compact_gpu_unpack_matches_numpy_encode():
    fens = [
        chess.STARTING_FEN,
        # En passant legal + mixed castling rights
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        "r3k2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R3K2R b KQkq - 4 5",
        # White in check
        "rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3",
        # Black in check
        "rnbqkbnr/pppp1ppp/8/4p2Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2",
    ]
    boards = [chess.Board(f) for f in fens]
    pieces_np, meta_np = boards_to_compact_batch(boards)
    unpacked = unpack_batch_to_tensor(
        torch.from_numpy(pieces_np),
        torch.from_numpy(meta_np),
    ).numpy()

    for i, board in enumerate(boards):
        expected = encode_board(board)
        np.testing.assert_allclose(unpacked[i], expected, atol=1e-6)


def test_move_roundtrip_special_positions():
    special_fens = [
        # White promotion (straight + two diagonal captures -> Q, R, B, N)
        "1n1n4/2P5/8/8/8/8/8/4K2k w - - 0 1",
        # Black promotion (straight + two diagonal captures -> Q, R, B, N)
        "4k2K/8/8/8/8/8/2p5/1N1N4 b - - 0 1",
        # White and Black kingside/queenside castling
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        # En passant (White and Black)
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",
    ]
    for fen in special_fens:
        board = chess.Board(fen)
        seen_indices = set()
        for move in board.legal_moves:
            idx = move_to_index(move, board.turn)
            assert 0 <= idx < POLICY_SIZE
            assert idx not in seen_indices, f"Duplicate policy index: {move.uci()} -> {idx}"
            seen_indices.add(idx)
            decoded = index_to_move(idx, board)
            assert decoded == move, f"Roundtrip mismatch: {move} != {decoded} (fen={fen})"

        mask = legal_move_mask(board)
        assert mask.sum() == len(seen_indices)


def test_move_roundtrip_random_playouts():
    rng = random.Random(1234)
    for _ in range(15):
        board = chess.Board()
        for _ in range(60):
            if board.is_game_over():
                break
            for move in board.legal_moves:
                idx = move_to_index(move, board.turn)
                assert index_to_move(idx, board) == move
            board.push(rng.choice(list(board.legal_moves)))


def test_lichess_white_perspective_sign_convention():
    # +300 cp for White: positive when White to move, negative when Black to move
    v_white = eval_to_value(cp=300, mate=None, turn=chess.WHITE)
    v_black = eval_to_value(cp=300, mate=None, turn=chess.BLACK)
    assert 0.45 < v_white < 0.55
    assert np.isclose(v_white, -v_black, atol=1e-6)
    assert abs(value_to_cp(v_white) - 300) <= 2

    # White mating in 5 (mate=+5): ~+1 for White, ~-1 for Black
    assert eval_to_value(cp=None, mate=5, turn=chess.WHITE) > 0.99
    assert eval_to_value(cp=None, mate=5, turn=chess.BLACK) < -0.99

    # MultiPV ranking for Black to move: cp=+69 is better for Black than cp=+163
    assert stm_rank_score(69, None, chess.BLACK) > stm_rank_score(163, None, chess.BLACK)
    # Mate speed preference: M3 > M10, and delaying loss -M10 > -M3
    assert stm_rank_score(None, 3, chess.WHITE) > stm_rank_score(None, 10, chess.WHITE)
    assert stm_rank_score(None, -10, chess.WHITE) > stm_rank_score(None, -3, chess.WHITE)
