from __future__ import annotations

import argparse
import sys

import chess
import torch

from src.mcts import MCTSConfig, MCTSEngine
from src.model import load_checkpoint


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


class UCIEngine:
    """Standard Universal Chess Interface (UCI) protocol handler."""

    def __init__(
        self,
        checkpoint_path: str,
        device_arg: str = "auto",
        simulations: int = 400,
        batch_size: int = 16,
        c_puct: float = 1.5,
    ):
        self.checkpoint_path = checkpoint_path
        self.device = resolve_device(device_arg)
        self.config = MCTSConfig(
            simulations=simulations,
            batch_size=batch_size,
            c_puct=c_puct,
            temperature=0.0,
            use_amp=(self.device.type == "cuda"),
        )
        self.engine: MCTSEngine | None = None
        self.board = chess.Board()
        self._last_base_fen: str | None = None
        self._last_moves_uci: list[str] = []

    def _ensure_loaded(self) -> None:
        if self.engine is not None:
            return
        print(
            f"[UCI] Loading checkpoint: {self.checkpoint_path} ({self.device})",
            file=sys.stderr,
            flush=True,
        )
        model, _ = load_checkpoint(self.checkpoint_path, device=self.device)
        self.engine = MCTSEngine(model=model, device=self.device, config=self.config)
        # Warm up GPU kernels so the first search move incurs no extra latency
        model.predict_board(
            chess.Board(), device=self.device, use_amp=self.config.use_amp
        )

    @staticmethod
    def _send(msg: str) -> None:
        print(msg, flush=True)

    def handle_uci(self) -> None:
        self._send("id name NeuralChess SE-ResNet")
        self._send("id author NeuralChess")
        self._send(
            f"option name Simulations type spin default {self.config.simulations} min 1 max 20000"
        )
        self._send(
            f"option name BatchSize type spin default {self.config.batch_size} min 1 max 64"
        )
        self._send(f"option name Cpuct type string default {self.config.c_puct}")
        self._send("uciok")

    def handle_setoption(self, tokens: list[str]) -> None:
        # Format: setoption name <Name> value <Value>
        if "name" not in tokens or "value" not in tokens:
            return
        name_idx = tokens.index("name") + 1
        val_idx = tokens.index("value")
        if val_idx <= name_idx:
            return
        opt_name = " ".join(tokens[name_idx:val_idx]).strip().lower()
        opt_val = " ".join(tokens[val_idx + 1 :]).strip()

        try:
            if opt_name == "simulations":
                self.config.simulations = max(1, int(opt_val))
            elif opt_name == "batchsize":
                self.config.batch_size = max(1, int(opt_val))
            elif opt_name == "cpuct":
                self.config.c_puct = max(0.1, float(opt_val))
        except ValueError:
            return

    def handle_position(self, tokens: list[str]) -> None:
        if len(tokens) < 2:
            return

        if tokens[1] == "startpos":
            base_board = chess.Board()
            idx = 2
        elif tokens[1] == "fen":
            fen_parts: list[str] = []
            idx = 2
            while idx < len(tokens) and tokens[idx] != "moves":
                fen_parts.append(tokens[idx])
                idx += 1
            try:
                base_board = chess.Board(" ".join(fen_parts))
            except ValueError:
                return
        else:
            return

        moves_uci: list[str] = []
        if idx < len(tokens) and tokens[idx] == "moves":
            moves_uci = tokens[idx + 1 :]

        base_fen = base_board.fen()

        # Reuse MCTS subtree when extending the exact same starting position by 0-2 plies
        can_reuse = (
            self.engine is not None
            and self._last_base_fen == base_fen
            and len(moves_uci) >= len(self._last_moves_uci)
            and moves_uci[: len(self._last_moves_uci)] == self._last_moves_uci
            and (len(moves_uci) - len(self._last_moves_uci)) <= 2
        )

        if can_reuse:
            assert self.engine is not None
            new_suffix = moves_uci[len(self._last_moves_uci) :]
            test_board = self.board.copy(stack=False)
            parsed_suffix: list[chess.Move] = []
            valid_suffix = True
            for uci_str in new_suffix:
                try:
                    mv = chess.Move.from_uci(uci_str)
                except ValueError:
                    valid_suffix = False
                    break
                if mv not in test_board.legal_moves:
                    valid_suffix = False
                    break
                test_board.push(mv)
                parsed_suffix.append(mv)

            if valid_suffix:
                for mv in parsed_suffix:
                    self.board.push(mv)
                    self.engine.advance_root(mv, self.board)
                self._last_base_fen = base_fen
                self._last_moves_uci = list(moves_uci)
                return

        # Full replay from the base board
        applied_uci: list[str] = []
        for uci_str in moves_uci:
            try:
                mv = chess.Move.from_uci(uci_str)
            except ValueError:
                break
            if mv not in base_board.legal_moves:
                break
            base_board.push(mv)
            applied_uci.append(uci_str)

        self.board = base_board
        if self.engine is not None:
            self.engine.reset(clear_cache=False)

        self._last_base_fen = base_fen
        self._last_moves_uci = applied_uci

    def handle_go(self, tokens: list[str]) -> None:
        self._ensure_loaded()
        assert self.engine is not None

        if self.board.is_game_over():
            self._send("bestmove 0000")
            return

        params: dict[str, int] = {}
        i = 1
        while i < len(tokens):
            key = tokens[i]
            if key in (
                "movetime",
                "nodes",
                "wtime",
                "btime",
                "winc",
                "binc",
                "movestogo",
                "depth",
            ):
                if i + 1 < len(tokens):
                    try:
                        params[key] = int(tokens[i + 1])
                    except ValueError:
                        pass
                    i += 2
                    continue
            i += 1

        simulations: int | None = None
        time_limit: float | None = None

        if "nodes" in params:
            simulations = max(1, params["nodes"])
        elif "movetime" in params:
            time_limit = max(0.05, (params["movetime"] - 50) / 1000.0)
        elif "wtime" in params or "btime" in params:
            rem_ms = (
                params.get("wtime", 60_000)
                if self.board.turn == chess.WHITE
                else params.get("btime", 60_000)
            )
            inc_ms = (
                params.get("winc", 0)
                if self.board.turn == chess.WHITE
                else params.get("binc", 0)
            )
            mtg = max(10, params.get("movestogo", 30))
            alloc_ms = (rem_ms / mtg) + inc_ms * 0.7
            alloc_ms = min(alloc_ms, rem_ms * 0.25)
            time_limit = max(0.05, (alloc_ms - 50) / 1000.0)
        else:
            simulations = self.config.simulations

        result = self.engine.search(
            self.board,
            simulations=simulations,
            time_limit=time_limit,
        )

        elapsed_ms = max(1, int(result.elapsed * 1000))
        nps = int(result.nodes / max(result.elapsed, 1e-4))
        pv_str = " ".join(m.uci() for m in result.pv) or result.best_move.uci()
        depth = max(1, len(result.pv))

        self._send(
            f"info depth {depth} nodes {result.nodes} nps {nps} "
            f"score cp {result.cp} time {elapsed_ms} pv {pv_str}"
        )
        self._send(f"bestmove {result.best_move.uci()}")

    def loop(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            tokens = line.split()
            cmd = tokens[0]

            if cmd == "uci":
                self.handle_uci()
            elif cmd == "isready":
                self._ensure_loaded()
                self._send("readyok")
            elif cmd == "setoption":
                self.handle_setoption(tokens)
            elif cmd == "ucinewgame":
                self.board = chess.Board()
                self._last_base_fen = None
                self._last_moves_uci = []
                if self.engine is not None:
                    self.engine.reset(clear_cache=True)
            elif cmd == "position":
                self.handle_position(tokens)
            elif cmd == "go":
                self.handle_go(tokens)
            elif cmd == "stop":
                pass
            elif cmd == "quit":
                break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuralChess UCI Engine")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pt",
        help="Path to a trained model checkpoint",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=400,
        help="Default MCTS simulations per move",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="MCTS neural network batch size",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    uci = UCIEngine(
        checkpoint_path=args.checkpoint,
        device_arg=args.device,
        simulations=args.simulations,
        batch_size=args.batch_size,
    )
    uci.loop()


if __name__ == "__main__":
    main()
