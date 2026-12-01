from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
import time
from typing import Any

import chess
import numpy as np
import torch

from src.encoding import value_to_cp
from src.model import ChessResNet


@dataclass
class MCTSConfig:
    simulations: int = 400
    c_puct: float = 1.5
    batch_size: int = 16
    virtual_loss: float = 1.0
    cache_size: int = 100_000
    temperature: float = 0.0
    use_amp: bool = True


@dataclass
class SearchResult:
    best_move: chess.Move
    value: float  # Side-to-move value estimate in [-1, +1]
    cp: int       # Approximate side-to-move centipawn score
    nodes: int
    elapsed: float
    pv: list[chess.Move] = field(default_factory=list)
    top_moves: list[dict[str, Any]] = field(default_factory=list)


class MCTSNode:
    """Single search tree node representing a board position.

    value_sum is accumulated from the PARENT's perspective (the player who played `move`),
    so the parent always maximizes Q = child.value_sum / child.visits.
    """

    __slots__ = (
        "parent",
        "move",
        "prior",
        "visits",
        "value_sum",
        "children",
        "is_expanded",
        "terminal_value",
    )

    def __init__(
        self,
        prior: float,
        parent: MCTSNode | None = None,
        move: chess.Move | None = None,
    ):
        self.parent = parent
        self.move = move
        self.prior = float(prior)
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.children: dict[chess.Move, MCTSNode] = {}
        self.is_expanded: bool = False
        self.terminal_value: float | None = None

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    def expand(self, priors: dict[chess.Move, float]) -> None:
        if self.is_expanded:
            return
        for mv, p in priors.items():
            self.children[mv] = MCTSNode(prior=p, parent=self, move=mv)
        self.is_expanded = True


def _child_sort_key(child: MCTSNode) -> tuple[bool, int, float, float]:
    """Consistent move-ranking key prioritizing immediate mate-in-1, visits, Q-value, then prior."""
    return (child.terminal_value == -1.0, child.visits, child.q_value, child.prior)


def terminal_value(board: chess.Board) -> float | None:
    """Return the exact side-to-move outcome if the position is terminal, else None."""
    if board.is_checkmate():
        return -1.0  # Side to move is checkmated
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_fifty_moves()
        or board.is_repetition(3)
    ):
        return 0.0
    return None


def _cache_key(board: chess.Board) -> tuple:
    ep = board.ep_square if board.has_legal_en_passant() else None
    return (board.board_fen(), board.turn, board.castling_rights, ep)


class MCTSEngine:
    """Virtual-Loss Batched PUCT MCTS with LRU evaluation cache and tree reuse."""

    def __init__(
        self,
        model: ChessResNet,
        device: torch.device,
        config: MCTSConfig | None = None,
    ):
        self.model = model
        self.device = device
        self.config = config or MCTSConfig()
        self._cache: OrderedDict[tuple, tuple[dict[chess.Move, float], float]] = (
            OrderedDict()
        )
        self._root: MCTSNode | None = None
        self._root_fen: str | None = None

    def reset(self, clear_cache: bool = False) -> None:
        self._root = None
        self._root_fen = None
        if clear_cache:
            self._cache.clear()

    def advance_root(self, move: chess.Move, new_board: chess.Board) -> None:
        """Promote the child subtree matching the played move to become the new search root."""
        if self._root is not None and move in self._root.children:
            child = self._root.children[move]
            child.parent = None
            child.move = None
            self._root = child
            self._root_fen = new_board.fen()
        else:
            self._root = None
            self._root_fen = None

    def _cache_get(self, key: tuple) -> tuple[dict[chess.Move, float], float] | None:
        val = self._cache.get(key)
        if val is not None:
            self._cache.move_to_end(key)
        return val

    def _cache_put(
        self, key: tuple, priors: dict[chess.Move, float], value: float
    ) -> None:
        if self.config.cache_size <= 0:
            return
        self._cache[key] = (priors, value)
        self._cache.move_to_end(key)
        if len(self._cache) > self.config.cache_size:
            self._cache.popitem(last=False)

    def _eval_single(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        key = _cache_key(board)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        priors, value = self.model.predict_board(
            board,
            device=self.device,
            use_amp=self.config.use_amp,
        )
        self._cache_put(key, priors, value)
        return priors, value

    def _select_child(self, node: MCTSNode) -> tuple[chess.Move, MCTSNode]:
        c_puct = self.config.c_puct
        parent_sqrt = math.sqrt(max(1, node.visits))
        best_score = -1e18
        best_move: chess.Move | None = None
        best_child: MCTSNode | None = None

        for mv, child in node.children.items():
            q = child.value_sum / child.visits if child.visits > 0 else 0.0
            u = c_puct * child.prior * parent_sqrt / (1.0 + child.visits)
            score = q + u
            if score > best_score:
                best_score = score
                best_move = mv
                best_child = child

        assert best_move is not None and best_child is not None
        return best_move, best_child

    def _backpropagate(self, path: list[MCTSNode], leaf_value: float) -> None:
        """Propagate leaf evaluation up the traversed path.

        leaf_value is from the perspective of the side to move at the leaf node, so the leaf
        node receives (-leaf_value) for its parent and the sign flips at every ply upward.
        """
        v = -leaf_value
        for node in reversed(path):
            node.visits += 1
            node.value_sum += v
            v = -v

    def _extract_pv(
        self,
        root: MCTSNode,
        first_move: chess.Move | None = None,
        max_len: int = 12,
    ) -> list[chess.Move]:
        pv: list[chess.Move] = []
        node = root
        if first_move is not None and first_move in node.children:
            pv.append(first_move)
            node = node.children[first_move]

        while len(pv) < max_len:
            if not node.children:
                break
            best_mv, best_ch = max(
                node.children.items(),
                key=lambda kv: _child_sort_key(kv[1]),
            )
            if best_ch.visits == 0 and best_ch.terminal_value != -1.0:
                break
            pv.append(best_mv)
            node = best_ch
        return pv

    def search(
        self,
        board: chess.Board,
        simulations: int | None = None,
        time_limit: float | None = None,
    ) -> SearchResult:
        """Run Batched PUCT MCTS from the given board and return the best move with analysis."""
        t0 = time.perf_counter()
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("No legal moves available — the game is already over.")

        # Return immediately on forced single legal move (with a single fast eval)
        if len(legal_moves) == 1:
            only_move = legal_moves[0]
            _, val = self._eval_single(board)
            elapsed = time.perf_counter() - t0
            return SearchResult(
                best_move=only_move,
                value=val,
                cp=value_to_cp(val),
                nodes=1,
                elapsed=elapsed,
                pv=[only_move],
                top_moves=[
                    {
                        "uci": only_move.uci(),
                        "san": board.san(only_move),
                        "visits": 1,
                        "prior": 1.0,
                        "q": round(val, 4),
                    }
                ],
            )

        # Reuse the existing subtree if the board FEN matches the cached root
        board_fen = board.fen()
        if self._root is not None and self._root_fen == board_fen:
            root = self._root
        else:
            root = MCTSNode(prior=1.0)
            self._root = root
            self._root_fen = board_fen

        # Expand root if needed
        root_init_val = 0.0
        if not root.is_expanded:
            priors, root_init_val = self._eval_single(board)
            root.expand(priors)

        # Determine search budget
        if simulations is None and time_limit is None:
            target_sims = self.config.simulations
        elif simulations is not None:
            target_sims = max(1, int(simulations))
        else:
            target_sims = 50_000  # Safety upper bound for time-limited search

        batch_size = max(1, int(self.config.batch_size))
        vloss = float(self.config.virtual_loss)
        sims_done = 0

        while sims_done < target_sims:
            if time_limit is not None and sims_done > 0:
                if (time.perf_counter() - t0) >= time_limit:
                    break

            cur_batch_n = min(batch_size, target_sims - sims_done)

            # Each entry: (path, leaf_node, cache_key_or_none, immediate_val_or_none)
            batch_entries: list[
                tuple[list[MCTSNode], MCTSNode, tuple | None, float | None]
            ] = []
            unique_gpu_nodes: dict[int, tuple[MCTSNode, chess.Board, tuple]] = {}

            for _ in range(cur_batch_n):
                node = root
                sim_board = board.copy(stack=True)
                path: list[MCTSNode] = [root]

                # Temporarily increment root visits so parent_sqrt stays fresh within the batch
                root.visits += 1

                while node.is_expanded and node.children:
                    mv, child = self._select_child(node)
                    child.visits += 1
                    child.value_sum -= vloss
                    sim_board.push(mv)
                    node = child
                    path.append(node)

                # Terminal state check
                if node.terminal_value is None:
                    tv = terminal_value(sim_board)
                    if tv is not None:
                        node.terminal_value = tv

                if node.terminal_value is not None:
                    batch_entries.append((path, node, None, node.terminal_value))
                else:
                    key = _cache_key(sim_board)
                    cached = self._cache_get(key)
                    if cached is not None:
                        priors, val = cached
                        node.expand(priors)
                        batch_entries.append((path, node, key, val))
                    else:
                        node_id = id(node)
                        if node_id not in unique_gpu_nodes:
                            unique_gpu_nodes[node_id] = (node, sim_board, key)
                        batch_entries.append((path, node, key, None))

            # Single batched neural network forward pass for all uncached leaves
            gpu_results: dict[int, float] = {}
            if unique_gpu_nodes:
                node_ids = list(unique_gpu_nodes.keys())
                boards_to_eval = [unique_gpu_nodes[nid][1] for nid in node_ids]
                priors_list, values_list = self.model.predict_batch(
                    boards_to_eval,
                    device=self.device,
                    use_amp=self.config.use_amp,
                )
                for nid, priors, val in zip(node_ids, priors_list, values_list):
                    leaf_node, _, key = unique_gpu_nodes[nid]
                    self._cache_put(key, priors, val)
                    leaf_node.expand(priors)
                    gpu_results[nid] = val

            # Revert virtual loss and backpropagate true values
            for path, leaf_node, _, imm_val in batch_entries:
                root.visits -= 1
                for n in path[1:]:
                    n.visits -= 1
                    n.value_sum += vloss

                leaf_val = imm_val if imm_val is not None else gpu_results[id(leaf_node)]
                self._backpropagate(path, leaf_val)

            sims_done += cur_batch_n

        # Select the best move
        children_items = list(root.children.items())
        if self.config.temperature <= 1e-6:
            best_move, best_child = max(
                children_items,
                key=lambda kv: _child_sort_key(kv[1]),
            )
        else:
            visits_arr = np.array([c.visits for _, c in children_items], dtype=np.float64)
            if visits_arr.sum() == 0:
                probs = np.array([c.prior for _, c in children_items], dtype=np.float64)
            else:
                scaled = np.power(visits_arr, 1.0 / self.config.temperature)
                probs = scaled / scaled.sum()
            chosen_idx = int(np.random.choice(len(children_items), p=probs))
            best_move, best_child = children_items[chosen_idx]

        # Root value estimate: exact +1.0 for immediate mate-in-1, else visit-weighted average Q
        total_child_visits = sum(c.visits for _, c in children_items)
        if best_child.terminal_value == -1.0:
            root_value = 1.0
        elif total_child_visits > 0:
            root_value = (
                sum(c.value_sum for _, c in children_items) / float(total_child_visits)
            )
        else:
            root_value = root_init_val

        # Top-5 candidate moves ranked consistently with best_move selection
        ranked = sorted(
            children_items,
            key=lambda kv: _child_sort_key(kv[1]),
            reverse=True,
        )[:5]
        top_moves = [
            {
                "uci": mv.uci(),
                "san": board.san(mv),
                "visits": ch.visits,
                "prior": round(ch.prior, 4),
                "q": round(ch.q_value, 4),
            }
            for mv, ch in ranked
        ]

        elapsed = time.perf_counter() - t0
        return SearchResult(
            best_move=best_move,
            value=float(root_value),
            cp=value_to_cp(root_value),
            nodes=sims_done,
            elapsed=elapsed,
            pv=self._extract_pv(root, first_move=best_move),
            top_moves=top_moves,
        )
