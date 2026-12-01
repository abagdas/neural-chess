from __future__ import annotations

import math

import chess
import numpy as np
import torch
import torch.nn.functional as F

NUM_INPUT_CHANNELS = 18
NUM_POLICY_PLANES = 73
POLICY_SIZE = NUM_POLICY_PLANES * 8 * 8
NO_EP_SQUARE = 64

# Lichess centipawn-to-win-expectancy scaling factor: tanh(cp * K)
LICHESS_CP_K = 0.00184104

QUEEN_DIRS: tuple[tuple[int, int], ...] = (
    (1, 0),    # N
    (1, 1),    # NE
    (0, 1),    # E
    (-1, 1),   # SE
    (-1, 0),   # S
    (-1, -1),  # SW
    (0, -1),   # W
    (1, -1),   # NW
)
QUEEN_DIR_TO_IDX: dict[tuple[int, int], int] = {d: i for i, d in enumerate(QUEEN_DIRS)}

KNIGHT_DELTAS: tuple[tuple[int, int], ...] = (
    (2, 1),
    (1, 2),
    (-1, 2),
    (-2, 1),
    (-2, -1),
    (-1, -2),
    (1, -2),
    (2, -1),
)
KNIGHT_DELTA_TO_IDX: dict[tuple[int, int], int] = {
    d: i for i, d in enumerate(KNIGHT_DELTAS)
}

UNDERPROMO_PIECES: tuple[chess.PieceType, ...] = (
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
)
UNDERPROMO_PIECE_TO_IDX: dict[chess.PieceType, int] = {
    p: i for i, p in enumerate(UNDERPROMO_PIECES)
}
UNDERPROMO_DFS: tuple[int, ...] = (-1, 0, 1)
UNDERPROMO_DF_TO_IDX: dict[int, int] = {d: i for i, d in enumerate(UNDERPROMO_DFS)}


def board_to_compact(board: chess.Board) -> tuple[np.ndarray, int, int]:
    """Encode a board into a compact 66-byte canonical representation (side-to-move perspective).

    Returns:
        pieces: uint8 array of shape (64,) with values 0 (empty), 1..6 (our pieces), 7..12 (opponent).
        flags: bitmask for castling rights (bits 0..3) and in-check flag (bit 4).
        ep_sq: canonical en passant target square (0..63), or NO_EP_SQUARE (64) if unavailable.
    """
    pieces = np.zeros(64, dtype=np.uint8)
    us = board.turn
    them = not us
    flip = us == chess.BLACK

    for sq, piece in board.piece_map().items():
        canon_sq = chess.square_mirror(sq) if flip else sq
        offset = 0 if piece.color == us else 6
        pieces[canon_sq] = offset + piece.piece_type

    flags = 0
    if board.has_kingside_castling_rights(us):
        flags |= 1 << 0
    if board.has_queenside_castling_rights(us):
        flags |= 1 << 1
    if board.has_kingside_castling_rights(them):
        flags |= 1 << 2
    if board.has_queenside_castling_rights(them):
        flags |= 1 << 3
    if board.is_check():
        flags |= 1 << 4

    if board.ep_square is not None and board.has_legal_en_passant():
        ep_sq = chess.square_mirror(board.ep_square) if flip else board.ep_square
    else:
        ep_sq = NO_EP_SQUARE

    return pieces, flags, ep_sq


def boards_to_compact_batch(
    boards: list[chess.Board],
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a list of boards into compact uint8 batch arrays."""
    bsz = len(boards)
    pieces_batch = np.zeros((bsz, 64), dtype=np.uint8)
    meta_batch = np.zeros((bsz, 2), dtype=np.uint8)

    for i, board in enumerate(boards):
        pieces, flags, ep_sq = board_to_compact(board)
        pieces_batch[i] = pieces
        meta_batch[i, 0] = flags
        meta_batch[i, 1] = ep_sq

    return pieces_batch, meta_batch


_FLAG_SHIFTS_CACHE: dict[torch.device, torch.Tensor] = {}


def unpack_batch_to_tensor(
    pieces: torch.Tensor,
    meta: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sync-free, torch.compile-friendly unpacking of compact (B, 64) + (B, 2) tensors into (B, 18, 8, 8)."""
    device = pieces.device
    bsz = pieces.shape[0]

    # Channels 0..11: friendly (1..6) and opponent (7..12) piece planes
    piece_planes = (
        F.one_hot(pieces.long(), num_classes=13)[..., 1:]
        .to(dtype)
        .transpose(1, 2)
    )  # (B, 12, 64)

    # Flags bits 0..3 -> castling rights (channels 12..15); bit 4 -> in-check (channel 17)
    shifts = _FLAG_SHIFTS_CACHE.get(device)
    if shifts is None:
        shifts = torch.arange(5, device=device, dtype=torch.int32).unsqueeze(0)
        _FLAG_SHIFTS_CACHE[device] = shifts
    flags = meta[:, 0].to(torch.int32).unsqueeze(1)  # (B, 1)
    flag_bits = ((flags >> shifts) & 1).to(dtype).unsqueeze(2).expand(bsz, 5, 64)
    castling_planes = flag_bits[:, :4, :]  # (B, 4, 64)
    check_plane = flag_bits[:, 4:5, :]     # (B, 1, 64)

    # Channel 16: en passant target square (0..63); NO_EP_SQUARE (64) maps to all zeros with zero sync
    ep_plane = (
        F.one_hot(meta[:, 1].long(), num_classes=NO_EP_SQUARE + 1)[:, :64]
        .to(dtype)
        .unsqueeze(1)
    )  # (B, 1, 64)

    x = torch.cat((piece_planes, castling_planes, ep_plane, check_plane), dim=1)
    return x.view(bsz, NUM_INPUT_CHANNELS, 8, 8)


def encode_board(board: chess.Board) -> np.ndarray:
    """Encode a single board directly into a (18, 8, 8) float32 NumPy array."""
    pieces, flags, ep_sq = board_to_compact(board)
    planes = np.zeros((NUM_INPUT_CHANNELS, 64), dtype=np.float32)

    non_empty = pieces > 0
    if np.any(non_empty):
        sq_indices = np.nonzero(non_empty)[0]
        planes[pieces[non_empty] - 1, sq_indices] = 1.0

    for bit_idx in range(4):
        if (flags >> bit_idx) & 1:
            planes[12 + bit_idx, :] = 1.0

    if ep_sq < NO_EP_SQUARE:
        planes[16, ep_sq] = 1.0

    if (flags >> 4) & 1:
        planes[17, :] = 1.0

    return planes.reshape(NUM_INPUT_CHANNELS, 8, 8)


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    """Map a chess move into the AlphaZero 73x8x8 = 4672 canonical action space."""
    from_sq = move.from_square
    to_sq = move.to_square

    if turn == chess.BLACK:
        from_sq = chess.square_mirror(from_sq)
        to_sq = chess.square_mirror(to_sq)

    from_r, from_f = divmod(from_sq, 8)
    to_r, to_f = divmod(to_sq, 8)

    dr = to_r - from_r
    df = to_f - from_f

    # Underpromotions (knight, bishop, rook) occupy planes 64..72
    if move.promotion is not None and move.promotion != chess.QUEEN:
        if dr != 1 or df not in UNDERPROMO_DF_TO_IDX:
            raise ValueError(f"Invalid underpromotion move geometry: {move.uci()}")
        plane = 64 + UNDERPROMO_DF_TO_IDX[df] * 3 + UNDERPROMO_PIECE_TO_IDX[move.promotion]
        return plane * 64 + from_sq

    # Knight moves occupy planes 56..63
    if (dr, df) in KNIGHT_DELTA_TO_IDX:
        plane = 56 + KNIGHT_DELTA_TO_IDX[(dr, df)]
        return plane * 64 + from_sq

    # Queen-like sliding moves (including queen promotions) occupy planes 0..55
    dist = max(abs(dr), abs(df))
    if dist == 0:
        raise ValueError(f"Zero-distance move cannot be encoded: {move.uci()}")
    step_r = 0 if dr == 0 else dr // abs(dr)
    step_f = 0 if df == 0 else df // abs(df)

    if (dr != 0 and df != 0 and abs(dr) != abs(df)) or (
        step_r,
        step_f,
    ) not in QUEEN_DIR_TO_IDX:
        raise ValueError(f"Invalid sliding move geometry: {move.uci()}")

    dir_idx = QUEEN_DIR_TO_IDX[(step_r, step_f)]
    plane = dir_idx * 7 + (dist - 1)
    return plane * 64 + from_sq


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """Decode an AlphaZero policy index (0..4671) back into a chess.Move for the given board."""
    if index < 0 or index >= POLICY_SIZE:
        raise ValueError(f"Policy index out of range [0, {POLICY_SIZE}): {index}")

    plane, from_sq = divmod(index, 64)
    from_r, from_f = divmod(from_sq, 8)
    promotion: chess.PieceType | None = None

    if plane < 56:
        dir_idx, dist_m1 = divmod(plane, 7)
        dr, df = QUEEN_DIRS[dir_idx]
        dist = dist_m1 + 1
        to_r = from_r + dr * dist
        to_f = from_f + df * dist
    elif plane < 64:
        dr, df = KNIGHT_DELTAS[plane - 56]
        to_r = from_r + dr
        to_f = from_f + df
    else:
        df_idx, piece_idx = divmod(plane - 64, 3)
        to_r = from_r + 1
        to_f = from_f + UNDERPROMO_DFS[df_idx]
        promotion = UNDERPROMO_PIECES[piece_idx]

    if not (0 <= to_r < 8 and 0 <= to_f < 8):
        raise ValueError(f"Decoded destination square out of board bounds for index {index}")

    to_sq = to_r * 8 + to_f

    if board.turn == chess.BLACK:
        actual_from = chess.square_mirror(from_sq)
        actual_to = chess.square_mirror(to_sq)
    else:
        actual_from = from_sq
        actual_to = to_sq

    # Queen promotions share sliding planes; infer promotion when a pawn reaches the last rank
    if promotion is None and to_r == 7:
        piece = board.piece_at(actual_from)
        if piece is not None and piece.piece_type == chess.PAWN:
            promotion = chess.QUEEN

    return chess.Move(actual_from, actual_to, promotion=promotion)


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """Return a float32 mask of shape (4672,) with 1.0 at legal move indices."""
    mask = np.zeros(POLICY_SIZE, dtype=np.float32)
    turn = board.turn

    for move in board.legal_moves:
        mask[move_to_index(move, turn)] = 1.0

    return mask


def stm_rank_score(cp: int | None, mate: int | None, turn: chess.Color) -> int:
    """Rank Stockfish White-perspective evaluations from the side-to-move's perspective."""
    if mate is not None:
        stm_mate = mate if turn == chess.WHITE else -mate
        if stm_mate > 0:
            return 100_000 - stm_mate
        if stm_mate < 0:
            return -100_000 - stm_mate
        return -100_000

    if cp is not None:
        return cp if turn == chess.WHITE else -cp

    return -1_000_000


def eval_to_value(cp: int | None, mate: int | None, turn: chess.Color) -> float:
    """Convert a White-perspective Stockfish score (cp or mate) into a [-1, +1] STM target value."""
    if mate is not None:
        stm_mate = mate if turn == chess.WHITE else -mate
        if stm_mate > 0:
            return float(1.0 - 0.001 * min(stm_mate, 20))
        if stm_mate < 0:
            return float(-(1.0 - 0.001 * min(abs(stm_mate), 20)))
        return -1.0

    if cp is not None:
        stm_cp = cp if turn == chess.WHITE else -cp
        return float(math.tanh(stm_cp * LICHESS_CP_K))

    raise ValueError("Either 'cp' or 'mate' evaluation must be provided.")


def value_to_cp(value: float) -> int:
    """Convert a [-1, +1] value estimate back into an approximate centipawn score."""
    clamped = max(-0.995, min(0.995, float(value)))
    return int(round(math.atanh(clamped) / LICHESS_CP_K))
