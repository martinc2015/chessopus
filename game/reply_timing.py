"""Ritmo visual del motor para partidas con reloj, usando el perfil local."""

import json
from functools import lru_cache
from pathlib import Path
from random import random

import chess

from engine.personal import position_key


RANGES = {
    "repertoire": (0.5, 2), "obvious": (1, 3), "normal": (3, 8),
    "tactical": (8, 20), "endgame": (5, 15),
}
PROFILE = Path(__file__).resolve().parents[1] / "static/js/response-timing-profile.json"


@lru_cache(maxsize=1)
def _samples():
    try:
        return json.loads(PROFILE.read_bytes()).get("seconds", {})
    except (OSError, ValueError):
        return {}


def reply_metadata(engine, fen, uci, metadata):
    """Distingue una jugada conocida de una posición con otras jugadas de libro."""
    book_move = bool(metadata.get("book"))
    policy = getattr(engine, "policy", None)
    if book_move and policy is not None:
        key = position_key(fen)
        counts = policy.get("recent_book", {}).get(key) or policy["positions"].get(key, {})
        book_move = counts.get(uci, 0) > 0
    return {**metadata, "book_move": book_move}


def _classify(board, move, metadata):
    moves = list(board.legal_moves)
    count = len(moves)
    in_check = board.is_check()
    endgame = len(board.piece_map()) <= 12
    if metadata.get("book_move", metadata.get("book")) and not endgame and board.fullmove_number <= 10:
        return "repertoire", min(1, count / 55)
    if count == 1 or (in_check and count == 2):
        return "obvious", 0.18 if count == 1 else 0.45
    if board.san(move).endswith("#"):
        return "obvious", 0.24

    forcing = sum(board.is_capture(m) or bool(m.promotion) or board.gives_check(m) for m in moves)
    defended = board.is_capture(move) and board.is_attacked_by(not board.turn, move.to_square)
    complexity = min(1, 0.42 * min(count / 42, 1) + 0.38 * min(forcing / 8, 1)
                     + 0.14 * in_check + 0.12 * defended)
    if move.promotion:
        complexity = max(complexity, 0.7)
    if endgame:
        advanced = any(chess.square_rank(square) >= 5 for square in board.pieces(chess.PAWN, chess.WHITE))
        advanced |= any(chess.square_rank(square) <= 2 for square in board.pieces(chess.PAWN, chess.BLACK))
        if advanced:
            complexity = min(1, complexity + 0.22)
        if complexity >= 0.42 or in_check:
            return "endgame", complexity
    elif complexity >= 0.64 or move.promotion or (in_check and forcing >= 3):
        return "tactical", complexity
    obvious = count <= 3 or (metadata.get("probability", 0) >= 0.92 and complexity < 0.42)
    return ("obvious" if obvious else "normal"), complexity


def reply_seconds(board, move, metadata):
    category, complexity = _classify(board, move, metadata)
    if category == "repertoire":
        return 0.0
    low, high = RANGES[category]
    samples = _samples().get(category, (low, high))
    offset = random() ** (1.55 - 1.10 * complexity) * (len(samples) - 1)
    index = min(int(offset), len(samples) - 2)
    seconds = samples[index] + (offset - index) * (samples[index + 1] - samples[index])
    return min(high, max(low, seconds))
