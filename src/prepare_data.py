from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm

from src.encoding import (
    board_to_compact,
    eval_to_value,
    move_to_index,
    stm_rank_score,
)

REPO_ID = "Lichess/chess-position-evaluations"


def fen_hash64(fen: str) -> int:
    """Deterministic 64-bit FEN digest used for deduplication and preventing train/val leakage."""
    return int.from_bytes(
        hashlib.blake2b(fen.encode("ascii"), digest_size=8).digest(),
        "little",
    )


def pick_best_pv(
    group_rows: list[tuple[str | None, int | None, int | None, int | None]],
    turn: chess.Color,
    min_depth: int,
) -> tuple[str, int | None, int | None] | None:
    """Select the highest-depth, best side-to-move line among MultiPV rows for a single FEN.

    Each element of group_rows is (line, depth, cp, mate).
    """
    best_key: tuple[int, int] | None = None
    best_payload: tuple[str, int | None, int | None] | None = None

    for line, depth, cp, mate in group_rows:
        if not line or depth is None or depth < min_depth:
            continue
        if cp is None and mate is None:
            continue

        key = (int(depth), stm_rank_score(cp, mate, turn))
        if best_key is None or key > best_key:
            best_key = key
            best_payload = (line, cp, mate)

    return best_payload


def process_fen_group(
    fen: str,
    group_rows: list[tuple[str | None, int | None, int | None, int | None]],
    min_depth: int,
    seen_hashes: set[int],
) -> tuple[np.ndarray, int, int, int, float] | None:
    """Validate, deduplicate, and encode a grouped FEN entry into compact training format."""
    h = fen_hash64(fen)
    if h in seen_hashes:
        return None

    # Fast side-to-move check before constructing a chess.Board
    if " w " in fen:
        turn = chess.WHITE
    elif " b " in fen:
        turn = chess.BLACK
    else:
        return None

    picked = pick_best_pv(group_rows, turn, min_depth)
    if picked is None:
        return None

    line, cp, mate = picked
    best_uci = line.split(" ", 1)[0].strip()
    if len(best_uci) < 4:
        return None

    full_fen = fen if fen.count(" ") >= 5 else f"{fen} 0 1"
    try:
        board = chess.Board(full_fen)
        move = chess.Move.from_uci(best_uci)
    except ValueError:
        return None

    if move not in board.legal_moves:
        return None

    try:
        move_idx = move_to_index(move, board.turn)
        value = eval_to_value(cp, mate, board.turn)
    except ValueError:
        return None

    pieces, flags, ep_sq = board_to_compact(board)
    seen_hashes.add(h)
    return pieces, flags, ep_sq, move_idx, value


def prepare_dataset_from_parquets(
    parquet_paths: list[str | Path],
    source_label: str,
    output_dir: str | Path,
    num_positions: int = 3_000_000,
    min_depth: int = 18,
    val_ratio: float = 0.03,
    seed: int = 42,
    min_valid_positions: int = 100,
) -> dict:
    """Stream, deduplicate, encode, and split positions from one or more Parquet shards."""
    t0 = time.time()
    pfs = [pq.ParquetFile(p) for p in parquet_paths]
    total_rows = sum(pf.metadata.num_rows for pf in pfs)

    rg_pairs: list[tuple[int, int]] = []
    for pf_idx, pf in enumerate(pfs):
        for rg_idx in range(pf.num_row_groups):
            rg_pairs.append((pf_idx, rg_idx))

    num_rgs = len(rg_pairs)
    print(
        f"[INFO] Shards: {len(pfs)} | Total rows: {total_rows:,} | Row groups: {num_rgs}"
    )

    target = int(num_positions)
    rng = np.random.default_rng(seed)
    order = rng.permutation(num_rgs)
    shuffled_rgs = [rg_pairs[i] for i in order]

    # Cap positions per row group on the first pass for balanced sampling across game phases/shards
    if num_rgs > 1:
        spread_rgs = min(num_rgs, 40) if target < 200_000 else num_rgs
        per_rg_cap: int | None = max(250, int((target * 1.25) / spread_rgs) + 1)
    else:
        per_rg_cap = None

    pieces_arr = np.empty((target, 64), dtype=np.uint8)
    meta_arr = np.empty((target, 2), dtype=np.uint8)
    policy_arr = np.empty((target,), dtype=np.uint16)
    value_arr = np.empty((target,), dtype=np.float16)

    seen_hashes: set[int] = set()
    count = 0

    pbar = tqdm(total=target, desc="Encoding positions", unit="pos", mininterval=0.5)

    # Pass 1 samples with a per-row-group cap; Pass 2 (if needed) fills remaining positions uncapped
    pass_caps: tuple[int | None, ...] = (
        (per_rg_cap, None) if per_rg_cap is not None else (None,)
    )
    for pass_cap in pass_caps:
        if count >= target:
            break
        for pf_idx, rg_idx in shuffled_rgs:
            if count >= target:
                break

            table = pfs[pf_idx].read_row_group(
                rg_idx,
                columns=["fen", "line", "depth", "cp", "mate"],
            )
            fens = table["fen"].to_pylist()
            lines = table["line"].to_pylist()
            depths = table["depth"].to_pylist()
            cps = table["cp"].to_pylist()
            mates = table["mate"].to_pylist()

            n_rows = len(fens)
            if n_rows == 0:
                continue

            rg_added = 0
            cur_fen: str | None = fens[0]
            group: list[tuple[str | None, int | None, int | None, int | None]] = []

            for i in range(n_rows):
                fen_i = fens[i]
                if fen_i != cur_fen:
                    res = process_fen_group(cur_fen, group, min_depth, seen_hashes)
                    if res is not None:
                        p64, flags, ep_sq, move_idx, val = res
                        pieces_arr[count] = p64
                        meta_arr[count, 0] = flags
                        meta_arr[count, 1] = ep_sq
                        policy_arr[count] = move_idx
                        value_arr[count] = np.float16(val)
                        count += 1
                        rg_added += 1
                        pbar.update(1)
                        if count >= target or (
                            pass_cap is not None and rg_added >= pass_cap
                        ):
                            cur_fen = None
                            break
                    cur_fen = fen_i
                    group = [(lines[i], depths[i], cps[i], mates[i])]
                else:
                    group.append((lines[i], depths[i], cps[i], mates[i]))

            # Flush the final FEN group in this row group
            if (
                cur_fen is not None
                and count < target
                and (pass_cap is None or rg_added < pass_cap)
            ):
                res = process_fen_group(cur_fen, group, min_depth, seen_hashes)
                if res is not None:
                    p64, flags, ep_sq, move_idx, val = res
                    pieces_arr[count] = p64
                    meta_arr[count, 0] = flags
                    meta_arr[count, 1] = ep_sq
                    policy_arr[count] = move_idx
                    value_arr[count] = np.float16(val)
                    count += 1
                    pbar.update(1)

    pbar.close()

    if count < min_valid_positions:
        raise RuntimeError(f"Not enough valid positions found (count={count}).")

    # Trim to actual collected count and shuffle globally before train/val split
    pieces_arr = pieces_arr[:count]
    meta_arr = meta_arr[:count]
    policy_arr = policy_arr[:count]
    value_arr = value_arr[:count]

    perm = rng.permutation(count)
    pieces_arr = pieces_arr[perm]
    meta_arr = meta_arr[perm]
    policy_arr = policy_arr[perm]
    value_arr = value_arr[perm]

    val_count = max(1, int(count * val_ratio))
    train_count = count - val_count

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "train_pieces.npy", pieces_arr[:train_count])
    np.save(out_dir / "train_meta.npy", meta_arr[:train_count])
    np.save(out_dir / "train_policy.npy", policy_arr[:train_count])
    np.save(out_dir / "train_value.npy", value_arr[:train_count])

    np.save(out_dir / "val_pieces.npy", pieces_arr[train_count:])
    np.save(out_dir / "val_meta.npy", meta_arr[train_count:])
    np.save(out_dir / "val_policy.npy", policy_arr[train_count:])
    np.save(out_dir / "val_value.npy", value_arr[train_count:])

    elapsed = time.time() - t0
    metadata = {
        "source": source_label,
        "num_shards": len(pfs),
        "total_positions": int(count),
        "train_positions": int(train_count),
        "val_positions": int(val_count),
        "min_depth": int(min_depth),
        "val_ratio": float(val_ratio),
        "seed": int(seed),
        "value_mean": float(value_arr.astype(np.float32).mean()),
        "value_std": float(value_arr.astype(np.float32).std()),
        "elapsed_sec": round(elapsed, 2),
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    disk_mb = sum(p.stat().st_size for p in out_dir.glob("*.npy")) / (1024**2)
    print("\n" + "=" * 60)
    print(f"[OK] Dataset preparation completed ({elapsed:.1f}s)")
    print(f"Total unique positions : {count:,}")
    print(f"Train / Val            : {train_count:,} / {val_count:,}")
    print(f"Total disk size        : {disk_mb:.1f} MB")
    print(
        f"Value mean / std       : {metadata['value_mean']:+.4f} / {metadata['value_std']:.4f}"
    )
    print(f"Output directory       : {out_dir}")
    print("=" * 60)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Lichess Stockfish Eval Parquet files into compact binary training arrays."
    )
    parser.add_argument(
        "--parquet-path",
        type=str,
        default=None,
        help="Path to a local parquet file (if omitted, downloads from Hugging Face automatically)",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Starting Hugging Face shard index (0..19, default: 0)",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Number of consecutive Hugging Face shards to stream and deduplicate (default: 1)",
    )
    parser.add_argument(
        "--num-positions",
        type=int,
        default=3_000_000,
        help="Target number of unique positions to collect (20000 recommended for smoke tests)",
    )
    parser.add_argument(
        "--min-depth",
        type=int,
        default=18,
        help="Minimum accepted Stockfish search depth",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.03,
        help="Validation split ratio (default: 0.03)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible shuffling",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Output directory for generated .npy dataset files",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Optional Hugging Face download cache directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.parquet_path:
        parquet_paths: list[str | Path] = [args.parquet_path]
        source_label = Path(args.parquet_path).name
    else:
        num_shards = max(1, int(args.num_shards))
        shard_ids = list(range(args.shard_index, args.shard_index + num_shards))
        parquet_paths = []
        for sid in shard_ids:
            filename = f"data/data_{sid:04d}.parquet"
            print(f"[INFO] Downloading/loading from Hugging Face: {REPO_ID}/{filename}")
            local_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                repo_type="dataset",
                cache_dir=args.cache_dir,
            )
            parquet_paths.append(local_path)
        if len(shard_ids) == 1:
            source_label = f"{REPO_ID}/data/data_{shard_ids[0]:04d}.parquet"
        else:
            source_label = (
                f"{REPO_ID}/data/data_{shard_ids[0]:04d}..{shard_ids[-1]:04d}.parquet"
            )

    prepare_dataset_from_parquets(
        parquet_paths=parquet_paths,
        source_label=source_label,
        output_dir=args.output_dir,
        num_positions=args.num_positions,
        min_depth=args.min_depth,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
