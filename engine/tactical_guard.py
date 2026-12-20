"""Narrow one-reply material guard; the personal policy and its weights stay intact."""
import math
import chess

VALUE = (0, 100, 320, 335, 500, 950, 0)
CLEAR_DROP = 205
SAFE_DROP = 160
MIN_ENGINE_ADVANTAGE = 105
SAFE_ENGINE_BAND = 145


def capture_value(board, move):
    victim = board.piece_type_at(move.to_square)
    captured = VALUE[victim or int(board.is_en_passant(move))]
    return captured + (VALUE[move.promotion] - VALUE[chess.PAWN] if move.promotion else 0)


def best_exchange_reply(board, target, remaining):
    """What the side to move can gain in legal captures on this square."""
    if remaining <= 0:
        return 0
    best = 0  # Choosing not to continue the exchange is allowed.
    for move in list(board.generate_legal_captures(to_mask=chess.BB_SQUARES[target])):
        gain = capture_value(board, move)
        board.push(move)
        try:
            gain -= best_exchange_reply(board, target, remaining - 1)
        finally:
            board.pop()
        best = max(best, gain)
    return best


def one_reply_drop(board, move):
    """Net piece loss after an immediate legal capture and possible recaptures."""
    taken = capture_value(board, move)
    board.push(move)
    try:
        best = 0
        for reply in list(board.generate_legal_captures()):
            victim = board.piece_type_at(reply.to_square)
            if victim not in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                continue
            gain = capture_value(board, reply) - taken
            if gain < CLEAR_DROP:
                continue
            board.push(reply)
            try:
                gain -= best_exchange_reply(board, reply.to_square, 3)
            finally:
                board.pop()
            best = max(best, gain)
        return best
    finally:
        board.pop()


def safeguarded_choice(board, moves, probabilities, chosen, rng, known_losses=None):
    """Keep the original draw unless a much safer move avoids a material blunder."""
    if len(moves) < 2 or one_reply_drop(board, moves[chosen]) < CLEAR_DROP:
        return chosen, float(probabilities[chosen])
    if known_losses is None:
        from .probe import losses
        try:
            known_losses = losses(board, moves)
        except Exception:
            # The normal policy is preferable to guessing about a sacrifice.
            return chosen, float(probabilities[chosen])
    if len(known_losses) != len(moves) or not math.isfinite(float(known_losses[chosen])):
        return chosen, float(probabilities[chosen])
    current = float(known_losses[chosen])
    if current < MIN_ENGINE_ADVANTAGE:
        return chosen, float(probabilities[chosen])
    candidates = []
    for j in sorted(range(len(moves)), key=lambda k: float(known_losses[k])):
        risk = float(known_losses[j])
        if not math.isfinite(risk):
            continue
        if risk + MIN_ENGINE_ADVANTAGE > current:
            break
        if candidates and risk > float(known_losses[candidates[0]]) + SAFE_ENGINE_BAND:
            break
        if one_reply_drop(board, moves[j]) <= SAFE_DROP:
            candidates.append(j)
    if not candidates:
        return chosen, float(probabilities[chosen])
    weights = [float(probabilities[j]) for j in candidates]
    total = sum(weights)
    if total <= 0:
        selected = candidates[0]
        return selected, 1.0
    k = rng.choices(range(len(candidates)), weights=weights, k=1)[0]
    return candidates[k], weights[k] / total
