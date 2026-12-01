from pathlib import Path

from fastapi import HTTPException
import pytest
import torch

from src.model import ChessResNet, save_checkpoint
from src.web_ui import AIMoveRequest, MoveRequest, NewGameRequest, create_app


def _endpoint(app, path: str, method: str):
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", set()):
            return route.endpoint
    raise AssertionError(f"Route not found: {method} {path}")


def _make_app(tmp_path: Path):
    torch.manual_seed(0)
    model = ChessResNet(num_blocks=1, channels=16)
    ckpt_path = tmp_path / "secret_dir_check" / "tiny_model.pt"
    save_checkpoint(ckpt_path, model, epoch=2)
    return create_app(str(ckpt_path), device_arg="cpu", simulations=12, batch_size=6)


def test_web_ui_state_hides_full_path_and_plays_turn(tmp_path: Path):
    app = _make_app(tmp_path)
    get_state = _endpoint(app, "/api/state", "GET")
    human_move = _endpoint(app, "/api/move", "POST")
    ai_move = _endpoint(app, "/api/ai_move", "POST")
    undo_move = _endpoint(app, "/api/undo", "POST")

    state = get_state()
    assert state["model_info"]["checkpoint"] == "tiny_model.pt"
    assert "secret_dir_check" not in state["model_info"]["checkpoint"]
    assert state["status"] == "playing"

    after_human = human_move(MoveRequest(uci="e2e4"))
    assert after_human["history"] == ["e4"]
    assert after_human["turn"] == "black"

    after_ai = ai_move(AIMoveRequest(simulations=12))
    assert len(after_ai["history"]) == 2
    assert after_ai["turn"] == "white"
    assert after_ai["analysis"]["nodes"] >= 1

    after_undo = undo_move()
    assert after_undo["history"] == []
    assert after_undo["turn"] == "white"


def test_web_ui_threefold_repetition_blocks_further_moves(tmp_path: Path):
    app = _make_app(tmp_path)
    new_game = _endpoint(app, "/api/new_game", "POST")
    human_move = _endpoint(app, "/api/move", "POST")
    ai_move = _endpoint(app, "/api/ai_move", "POST")

    new_game(NewGameRequest(human_color="white"))

    # Repeat the starting position three times via knight shuffling
    cycle = ["g1f3", "g8f6", "f3g1", "f6g8"]
    state = None
    for mv in cycle * 2:
        state = human_move(MoveRequest(uci=mv))

    assert state is not None
    assert state["status"] == "draw"
    assert state["legal_moves"] == {}

    # Further human moves must be rejected
    with pytest.raises(HTTPException) as exc_info:
        human_move(MoveRequest(uci="e2e4"))
    assert exc_info.value.status_code == 400

    # Further AI move requests must not advance the board
    fen_before = state["fen"]
    after_ai = ai_move(AIMoveRequest(simulations=12))
    assert after_ai["fen"] == fen_before
    assert after_ai["status"] == "draw"
