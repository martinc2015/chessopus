"""Convert substantial queen advantages without changing opening/middlegame style."""
import json
import math
from functools import lru_cache
from pathlib import Path

import chess
import chess.engine

PROFILE = Path(__file__).resolve().parents[1] / "data/nk_martin/queen_endgame_v1.json"
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
FEATURES = (
    "capture", "check", "king_approach", "queen_approach", "enemy_king_options",
    "edge_pressure", "move_bishop", "move_queen", "move_pawn", "move_king",
    "twofold", "pawn_progress", "defender_promotion_threat",
)


def eligible(board):
    side, opponent = board.turn, not board.turn
    if not board.pieces(chess.QUEEN, side) or len(board.pieces(chess.PAWN, opponent)) > 4:
        return False
    if any(board.pieces(k, opponent) for k in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)):
        return False
    lead = sum(value * (len(board.pieces(k, side)) - len(board.pieces(k, opponent)))
               for k, value in VALUES.items())
    return lead >= 7


def features(board, move):
    side = board.turn
    side_king, enemy_king = board.king(side), board.king(not side)
    kind = board.piece_type_at(move.from_square)
    capture = board.is_capture(move)
    checking = board.gives_check(move)
    approach = chess.square_distance(move.from_square, enemy_king) - chess.square_distance(move.to_square, enemy_king)
    rank_progress = (chess.square_rank(move.to_square) - chess.square_rank(move.from_square)) * (1 if side else -1)
    board.push(move)
    try:
        replies = list(board.legal_moves)
        escapes = [m.to_square for m in replies if m.from_square == enemy_king]
        def edge(square):
            f, r = chess.square_file(square), chess.square_rank(square)
            return min(f, 7-f, r, 7-r)
        return (
            float(capture), float(checking),
            approach / 2 if kind == chess.KING else 0.0,
            approach / 6 if kind == chess.QUEEN else 0.0,
            (4 - len(escapes)) / 4,
            (edge(enemy_king) - max(map(edge, escapes), default=edge(enemy_king))) / 3,
            float(kind == chess.BISHOP), float(kind == chess.QUEEN),
            float(kind == chess.PAWN), float(kind == chess.KING),
            float(board.is_repetition(2)), rank_progress / 2 if kind == chess.PAWN else 0.0,
            float(any(m.promotion for m in replies)),
        )
    finally:
        board.pop()


@lru_cache(maxsize=1)
def load_weights():
    try:
        record = json.loads(PROFILE.read_text(encoding="utf-8"))
        weights = tuple(float(x) for x in record["weights"])
        if record["id"] == "queen-endgame-v1" and record["features"] == list(FEATURES) and len(weights) == len(FEATURES) and all(math.isfinite(x) for x in weights):
            return weights
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def _non_draw_moves(board, moves):
    won, fresh, safe = [], [], []
    for move in moves:
        board.push(move)
        try:
            if board.is_checkmate():
                won.append(move)
                continue
            if board.is_stalemate() or board.is_insufficient_material() or board.is_fifty_moves() or board.is_repetition(3):
                continue
            safe.append(move)
            if not board.is_repetition(2):
                fresh.append(move)
        finally:
            board.pop()
    return won, fresh, safe


def closing_move(board, probe=None):
    """None means the normal personal policy and its safety checks stay in charge."""
    if not eligible(board) or (weights := load_weights()) is None:
        return None
    legal = list(board.legal_moves)
    won, fresh, safe = _non_draw_moves(board, legal)
    if won:
        return max(won, key=lambda m: sum(x*y for x, y in zip(weights, features(board, m))))
    if not safe:
        return None
    if probe is None:
        from .probe import local_probe
        probe = local_probe()
    try:
        # A one-PV verification first reliably picks up forced mates. MultiPV
        # then supplies only a short list of similarly winning alternatives.
        best = probe.analyse(board, chess.engine.Limit(nodes=6500), root_moves=safe, game="queen-close")
        move = best["pv"][0]
        score = best["score"].pov(board.turn)
        if score.is_mate() and score.mate() > 0:
            return move
        if score.score(mate_score=100000) < 450:
            return None
        options = probe.analyse(board, chess.engine.Limit(nodes=8000), multipv=min(4, len(safe)),
                                root_moves=safe, game="queen-close")
        options = [best, *options]
    except (chess.engine.EngineError, TimeoutError, KeyError, IndexError, OSError):
        return None
    scored = {}
    for result in options:
        if not result.get("pv") or "score" not in result:
            continue
        candidate = result["pv"][0]
        if candidate not in safe:
            continue
        ev = result["score"].pov(board.turn).score(mate_score=100000)
        scored[candidate] = max(scored.get(candidate, ev), ev)
    if not scored:
        return None
    top = max(scored.values())
    if top >= 90000:
        return max(scored, key=scored.get)
    good = [m for m, ev in scored.items() if ev >= max(450, top-50)]
    clean = [m for m in good if m in fresh]
    return max(clean or good, key=lambda m: scored[m] / 40 + 0.9 * sum(x*y for x,y in zip(weights, features(board,m))),
               default=None)
