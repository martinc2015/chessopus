"""Small optional personal-style layer. The model bundle remains read-only."""
import json
import logging
from pathlib import Path

import chess
import numpy as np

SCHEMA = 1
ADJUSTMENT_ID = "personal-extra-v1"
WIDTH = 30
MAX_LOG_SHIFT = 0.65

def design(board, moves):
    phase = 2 if board.occupied.bit_count() <= 12 else int(board.fullmove_number > 10)
    last = board.peek() if board.move_stack else None
    home = 0 if board.turn else 7
    us = board.turn
    rows = []
    for move in moves:
        piece = board.piece_type_at(move.from_square)
        capture = board.is_capture(move)
        pawn = piece == chess.PAWN
        target = move.to_square
        develops = piece in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(move.from_square) == home
        vector = [
            float(capture), float(board.gives_check(move)), float(board.is_castling(move)),
            float(develops), float(pawn),
            float(capture and last is not None and target == last.to_square),
            float(chess.square_file(target) in (3,4)),
            float(piece == chess.QUEEN), float(piece == chess.ROOK),
            float(bool(board.attackers(not us,target)) and not bool(board.attackers(us,target))),
        ]
        rows.append([v * (p == phase) for p in range(3) for v in vector])
    return np.asarray(rows, dtype=float)

def load_adjustment(model_path, baseline_sha256):
    path = Path(model_path).with_name("personal_extra_v1.json")
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
        if len(raw) > 16384:
            raise ValueError("style file too large")
        blob = json.loads(raw)
        weights = np.asarray(blob["weights"], dtype=float)
        if (blob["schema"] != SCHEMA or blob["id"] != ADJUSTMENT_ID
                or blob["baseline_sha256"] != baseline_sha256
                or weights.shape != (WIDTH,) or not np.all(np.isfinite(weights))
                or np.max(np.abs(weights)) > 3):
            raise ValueError("incompatible style file")
        weights.flags.writeable = False
        return weights
    except (OSError, TypeError, ValueError, KeyError):
        logging.getLogger(__name__).warning("Ajuste extra inválido; se conserva el modelo base.")
        return None

def reweight(board, moves, probabilities, weights):
    if weights is None or len(moves) < 2:
        return probabilities
    shifts = np.clip(design(board, moves) @ weights, -MAX_LOG_SHIFT, MAX_LOG_SHIFT)
    adjusted = np.asarray(probabilities, dtype=float) * np.exp(shifts)
    return adjusted / adjusted.sum()
