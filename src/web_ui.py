from __future__ import annotations

import argparse
from pathlib import Path
import threading
from typing import Any

import chess
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
import uvicorn

from src.encoding import value_to_cp
from src.mcts import MCTSConfig, MCTSEngine
from src.model import load_checkpoint

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class MoveRequest(BaseModel):
    uci: str


class AIMoveRequest(BaseModel):
    simulations: int | None = None


class NewGameRequest(BaseModel):
    human_color: str = "white"


class GameSession:
    """In-memory game state and MCTS session backing the local Web UI."""

    def __init__(self, engine: MCTSEngine, default_simulations: int = 400):
        self.engine = engine
        self.default_simulations = default_simulations
        self.board = chess.Board()
        self.human_color = chess.WHITE
        self.history_san: list[str] = []
        self.last_move: dict[str, str] | None = None
        self.last_analysis: dict[str, Any] = {
            "white_win_prob": 0.5,
            "white_cp": 0,
            "nodes": 0,
            "elapsed": 0.0,
            "pv": [],
            "top_moves": [],
        }

    def is_game_over(self) -> bool:
        """Consistent terminal check including 50-move and threefold repetition draws."""
        return (
            self.board.is_checkmate()
            or self.board.is_stalemate()
            or self.board.is_insufficient_material()
            or self.board.is_fifty_moves()
            or self.board.is_repetition(3)
        )

    def reset(self, human_color: str = "white") -> None:
        self.board = chess.Board()
        self.human_color = (
            chess.BLACK if human_color.lower() == "black" else chess.WHITE
        )
        self.history_san = []
        self.last_move = None
        self.engine.reset(clear_cache=False)
        self.last_analysis = {
            "white_win_prob": 0.5,
            "white_cp": 0,
            "nodes": 0,
            "elapsed": 0.0,
            "pv": [],
            "top_moves": [],
        }

    def push_move(self, move: chess.Move) -> None:
        san = self.board.san(move)
        self.board.push(move)
        self.history_san.append(san)
        self.last_move = {
            "from": chess.square_name(move.from_square),
            "to": chess.square_name(move.to_square),
        }
        self.engine.advance_root(move, self.board)

    def to_dict(self) -> dict[str, Any]:
        game_over = self.is_game_over()
        legal_map: dict[str, list[dict[str, Any]]] = {}
        if not game_over:
            for mv in self.board.legal_moves:
                src = chess.square_name(mv.from_square)
                dst = chess.square_name(mv.to_square)
                legal_map.setdefault(src, []).append(
                    {
                        "to": dst,
                        "uci": mv.uci(),
                        "promotion": mv.promotion is not None,
                    }
                )

        status = "playing"
        winner: str | None = None
        if self.board.is_checkmate():
            status = "checkmate"
            winner = "black" if self.board.turn == chess.WHITE else "white"
        elif self.board.is_stalemate():
            status = "stalemate"
        elif game_over:
            status = "draw"

        check_sq: str | None = None
        if self.board.is_check():
            king_sq = self.board.king(self.board.turn)
            if king_sq is not None:
                check_sq = chess.square_name(king_sq)

        return {
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "human_color": "white" if self.human_color == chess.WHITE else "black",
            "in_check": self.board.is_check(),
            "check_square": check_sq,
            "status": status,
            "winner": winner,
            "last_move": self.last_move,
            "legal_moves": legal_map,
            "history": self.history_san,
            "analysis": self.last_analysis,
        }


def create_app(
    checkpoint_path: str,
    device_arg: str = "auto",
    simulations: int = 400,
    batch_size: int = 16,
) -> FastAPI:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_arg == "auto"
        else torch.device(device_arg)
    )
    print(f"[WEB] Loading checkpoint: {checkpoint_path} ({device})")
    model, ckpt = load_checkpoint(checkpoint_path, device=device)
    cfg = MCTSConfig(
        simulations=simulations,
        batch_size=batch_size,
        use_amp=(device.type == "cuda"),
    )
    engine = MCTSEngine(model=model, device=device, config=cfg)
    # Warm up GPU kernels before serving requests
    model.predict_board(chess.Board(), device=device, use_amp=cfg.use_amp)

    session = GameSession(engine=engine, default_simulations=simulations)
    session_lock = threading.Lock()
    checkpoint_name = Path(checkpoint_path).name

    app = FastAPI(title="NeuralChess Web UI")
    app.state.session = session

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        with session_lock:
            state = session.to_dict()
            state["model_info"] = {
                "checkpoint": checkpoint_name,
                "device": str(device),
                "config": ckpt.get("config", {}),
                "epoch": ckpt.get("epoch", 0),
            }
            return state

    @app.post("/api/new_game")
    def new_game(req: NewGameRequest) -> dict[str, Any]:
        with session_lock:
            session.reset(human_color=req.human_color)
            return session.to_dict()

    @app.post("/api/move")
    def human_move(req: MoveRequest) -> dict[str, Any]:
        with session_lock:
            if session.is_game_over():
                raise HTTPException(status_code=400, detail="Game is already over")

            try:
                mv = chess.Move.from_uci(req.uci)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid UCI move") from exc

            if mv not in session.board.legal_moves:
                raise HTTPException(status_code=400, detail="Illegal move")

            session.push_move(mv)
            return session.to_dict()

    @app.post("/api/ai_move")
    def ai_move(req: AIMoveRequest) -> dict[str, Any]:
        with session_lock:
            if session.is_game_over():
                return session.to_dict()

            sims = (
                req.simulations
                if req.simulations is not None
                else session.default_simulations
            )
            sims = max(10, min(5000, int(sims)))
            ai_color = session.board.turn

            res = session.engine.search(session.board, simulations=sims)

            # Convert PV to SAN notation
            pv_san: list[str] = []
            tmp = session.board.copy()
            for pmv in res.pv[:8]:
                if pmv in tmp.legal_moves:
                    pv_san.append(tmp.san(pmv))
                    tmp.push(pmv)
                else:
                    break

            white_val = res.value if ai_color == chess.WHITE else -res.value
            session.last_analysis = {
                "white_win_prob": round(0.5 * (white_val + 1.0), 4),
                "white_cp": value_to_cp(white_val),
                "nodes": res.nodes,
                "elapsed": round(res.elapsed, 3),
                "pv": pv_san,
                "top_moves": res.top_moves,
            }

            session.push_move(res.best_move)
            return session.to_dict()

    @app.post("/api/undo")
    def undo_move() -> dict[str, Any]:
        with session_lock:
            if not session.board.move_stack:
                return session.to_dict()

            # Step back 1 or 2 plies to return to the human's turn
            pops = (
                2
                if (
                    session.board.turn == session.human_color
                    and len(session.board.move_stack) >= 2
                )
                else 1
            )
            for _ in range(pops):
                if session.board.move_stack:
                    session.board.pop()
                    if session.history_san:
                        session.history_san.pop()

            if session.board.move_stack:
                last = session.board.peek()
                session.last_move = {
                    "from": chess.square_name(last.from_square),
                    "to": chess.square_name(last.to_square),
                }
            else:
                session.last_move = None

            session.engine.reset(clear_cache=False)
            return session.to_dict()

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuralChess Local Web UI")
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
    parser.add_argument(
        "--host", type=str, default="127.0.0.1", help="Host interface to bind"
    )
    parser.add_argument("--port", type=int, default=8000, help="HTTP server port")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(
        checkpoint_path=args.checkpoint,
        device_arg=args.device,
        simulations=args.simulations,
        batch_size=args.batch_size,
    )
    print(f"[WEB] Open in your browser: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
