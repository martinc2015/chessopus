"""Un solo ajuste residual sobre la política de producción, con soporte protegido."""

from pathlib import Path

import chess
import numpy as np
from scipy.optimize import minimize

from engine.personal import PersonalEngine
from engine.style_features import phase
from history.archive import digest

FEATURES = ("capture", "check", "recapture", "equal_exchange", "pawn_move", "retreat")
WIDTH = 2 * len(FEATURES)
L2 = 0.08
MAX_SHIFT = 0.35
LOSS_LIMIT = 125
HALF_LIFE_DAYS = 90
FIT_PER_GAME = 12


def residual_design(board, moves, probabilities, book, trace, previous=None):
    stage = phase(board)
    if book or stage == 0 or "loss" not in trace:
        return None
    p = np.asarray(probabilities)
    idx = np.flatnonzero((trace["loss"] <= LOSS_LIMIT) & (p > 0))
    if len(idx) < 2:
        return None
    if previous is None and board.move_stack:
        previous = board.peek()
    features = np.zeros((len(idx), WIDTH))
    for j, i in enumerate(idx):
        move = moves[i]
        piece = board.piece_type_at(move.from_square)
        victim = board.piece_type_at(move.to_square)
        capture = board.is_capture(move)
        direction = chess.square_rank(move.to_square) - chess.square_rank(move.from_square)
        features[j, (stage - 1) * len(FEATURES):stage * len(FEATURES)] = (
            capture, board.gives_check(move),
            capture and previous is not None and previous.to_square == move.to_square,
            capture and piece == victim and piece != chess.PAWN,
            piece == chess.PAWN, direction < 0 if board.turn else direction > 0,
        )
    return idx, features


def tilt(probabilities, design, weights):
    if design is None:
        return probabilities
    idx, features = design
    result = np.array(probabilities, copy=True)
    mass = result[idx].sum()
    scores = result[idx] * np.exp(np.clip(features @ weights, -MAX_SHIFT, MAX_SHIFT))
    result[idx] = scores * (mass / scores.sum())
    return result


class Candidate(PersonalEngine):
    """Conserva la interfaz del motor y se puede probar con create_app(candidate)."""

    def __init__(self, base, checkpoint, seed=None):
        super().__init__(base, seed)
        if checkpoint["base_sha256"] != self.sha256:
            raise ValueError("Checkpoint incompatible con el modelo base")
        self.weights = np.asarray(checkpoint["weights"])
        if self.weights.shape != (WIDTH,) or not np.isfinite(self.weights).all():
            raise ValueError("Coeficientes inválidos")
        self.sha256 = digest((self.sha256 + checkpoint["content_sha256"]).encode())

    def probabilities(self, board, *, trace=None, previous=None):
        trace = {} if trace is None else trace
        moves, p, book = super().probabilities(board, trace=trace, previous=previous)
        design = residual_design(board, moves, p, book, trace, previous)
        return moves, tilt(p, design, self.weights), book


def checkpoint(base, weights, details):
    import json
    body = dict(base_sha256=digest(Path(base).read_bytes()), weights=list(weights), fit=details)
    body["content_sha256"] = digest(json.dumps(body, sort_keys=True).encode())
    return body


def fit(games, ages):
    """NLL condicional por partida, regularización y márgenes fijados antes de evaluar."""
    blocks = [(g, 2 ** (-age / HALF_LIFE_DAYS)) for g, age in zip(games, ages) if g]
    if not blocks:
        raise ValueError("No hay decisiones elegibles para el ajuste residual")
    total = sum(w for _, w in blocks)
    rows, logs, picks, starts, importance = [], [], [], [0], []
    for examples, weight in blocks:
        for x, base, chosen in examples:
            rows.append(x)
            logs.append(np.log(base))
            picks.append(starts[-1] + chosen)
            starts.append(starts[-1] + len(x))
            importance.append(weight / (len(examples) * total))
    x, log_base = np.concatenate(rows), np.concatenate(logs)
    starts = np.asarray(starts[:-1])
    sizes = np.array([len(row) for row in rows])
    importance = np.asarray(importance)

    def objective(w):
        score = log_base + x @ w
        peak = np.maximum.reduceat(score, starts)
        e = np.exp(score - np.repeat(peak, sizes))
        denom = np.add.reduceat(e, starts)
        p = e / np.repeat(denom, sizes)
        nll = (peak + np.log(denom) - score[picks]) @ importance
        gradient = (np.repeat(importance, sizes) * p) @ x - importance @ x[picks]
        return nll + L2 * (w @ w) / 2, gradient + L2 * w

    # Six active binary terms per phase, bounded so the fitted logit never hits clipping.
    bound = MAX_SHIFT / len(FEATURES)
    fitted = minimize(objective, np.zeros(WIDTH), jac=True, method="L-BFGS-B",
                      bounds=[(-bound, bound)] * WIDTH)
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return fitted.x.tolist(), dict(games=len(blocks), decisions=len(picks), objective=float(fitted.fun))
