"""Descriptores de cada alternativa legal, desde el punto de vista de quien mueve."""

import chess
from .evaluation import evaluate

VALUES = (0, 1, 3, 3, 5, 9, 20)
FEATURES = """white phase move_number pieces balance piece victim promotion from_file from_rank
to_file to_rank file_delta rank_delta check_before castle development recapture
source_attackers source_defenders source_risk target_attackers target_defenders exchange
check mate attacks_king attacks_minor attacks_rook attacks_queen mobility
distance_king distance_own_king passed_pawn isolated_pawn doubled_pawn pawn_neighbors
enemy_capture_gain enemy_capture_value material_offer distance_last_move
bishop_pair rook_open_file discovered_check center_pawn pawn_defended pinned_mover
en_passant_capture castling_rights_lost king_shield attacks_opp_half""".split()

OPP_HALF = (sum(chess.BB_RANKS[:4]), sum(chess.BB_RANKS[4:]))


def phase(board):
    if board.occupied.bit_count() <= 12:
        return 2
    return 0 if board.fullmove_number <= 10 else 1


def material(board, side):
    return sum(VALUES[p] * board.pieces_mask(p, side).bit_count() for p in range(1, 6))


def exchange(board, square, first, victim):
    """Intercambio estático aproximado en una casilla, con rayos X y retirada opcional."""
    occupied = board.occupied
    gains = [VALUES[victim]]
    side = first
    while True:
        attackers = board.attackers_mask(side, square, occupied) & occupied
        if not attackers:
            break
        for piece in range(1, 7):
            choices = attackers & board.pieces_mask(piece, side)
            if choices:
                break
        occupied ^= choices & -choices
        if (
            piece == chess.KING
            and board.attackers_mask(not side, square, occupied) & occupied
        ):
            break
        gains.append(VALUES[piece] - gains[-1])
        side = not side
    if len(gains) == 1:
        return 0
    gains.pop()
    while len(gains) > 1:
        last = gains.pop()
        gains[-1] = min(gains[-1], -last)
    return max(0, gains[0])


def candidates(board, moves, previous=None):
    us = board.turn
    them = not us
    count = board.occupied.bit_count()
    context = [
        int(us),
        phase(board),
        min(board.fullmove_number, 100),
        count,
        material(board, us) - material(board, them),
    ]
    checked = int(board.is_check())
    enemy_king = board.king(them)
    orient = (lambda sq: sq) if us else chess.square_mirror
    rows = []
    for move in moves:
        src, dst = move.from_square, move.to_square
        piece = board.piece_type_at(src)
        victim = board.piece_type_at(dst) or int(board.is_en_passant(move))
        f, r = chess.square_file(orient(src)), chess.square_rank(orient(src))
        tf, tr = chess.square_file(orient(dst)), chess.square_rank(orient(dst))
        castle = int(board.is_castling(move))
        source_attack = board.attackers_mask(them, src).bit_count()
        source_def = board.attackers_mask(us, src).bit_count()
        risk = exchange(board, src, them, piece) if source_attack else 0
        pinned = int(board.is_pinned(us, src))
        en_passant = int(board.is_en_passant(move))
        rights_before = board.castling_rights
        board.push(move)
        try:
            landing = move.promotion or piece
            attack = board.attacks_mask(dst)
            enemy = board.occupied_co[them]
            opp_attacks = board.attackers_mask(them, dst).bit_count()
            own_def = board.attackers_mask(us, dst).bit_count()
            cost = exchange(board, dst, them, landing) if opp_attacks else 0
            check = board.is_check()
            pawns = board.pawns & board.occupied_co[us]
            file_mask = chess.BB_FILES[tf]
            neighbors = chess.BB_FILES[tf - 1] if tf else 0
            if tf < 7:
                neighbors |= chess.BB_FILES[tf + 1]
            forward = (
                ~((1 << (8 * (chess.square_rank(dst) + 1))) - 1)
                if us
                else (1 << (8 * chess.square_rank(dst))) - 1
            )
            pawn = piece == chess.PAWN
            best_gain = best_victim = 0
            for reply in board.generate_legal_captures():
                target = board.piece_type_at(reply.to_square) or chess.PAWN
                best_victim = max(best_victim, VALUES[target])
                if VALUES[target] > best_gain:
                    gain = exchange(board, reply.to_square, them, target)
                    best_gain = max(best_gain, gain)
            rows.append(
                context
                + [
                    piece,
                    victim,
                    move.promotion or 0,
                    f,
                    r,
                    tf,
                    tr,
                    abs(tf - f),
                    tr - r,
                    checked,
                    castle,
                    int(piece in (2, 3) and r == 0),
                    int(bool(victim and previous and previous.to_square == dst)),
                    source_attack,
                    source_def,
                    risk,
                    opp_attacks,
                    own_def,
                    VALUES[victim] - cost,
                    int(check),
                    int(check and not any(board.legal_moves)),
                    (attack & chess.BB_KING_ATTACKS[enemy_king]).bit_count(),
                    (attack & enemy & (board.knights | board.bishops)).bit_count(),
                    (attack & enemy & board.rooks).bit_count(),
                    (attack & enemy & board.queens).bit_count(),
                    (attack & ~board.occupied_co[us]).bit_count(),
                    chess.square_distance(dst, enemy_king),
                    chess.square_distance(dst, board.king(us)),
                    int(
                        pawn
                        and not (
                            board.pawns & enemy & forward & (file_mask | neighbors)
                        )
                    ),
                    int(pawn and not (pawns & neighbors)),
                    int(pawn and (pawns & file_mask).bit_count() > 1),
                    (pawns & neighbors).bit_count() if pawn else 0,
                    best_gain,
                    best_victim,
                    int(cost > VALUES[victim]),
                    chess.square_distance(dst, previous.to_square) if previous else 8,
                    int(board.pieces_mask(chess.BISHOP, us).bit_count() == 2),
                    int(piece == chess.ROOK and not (board.pawns & chess.BB_FILES[tf])),
                    int(check and not (attack >> enemy_king) & 1),
                    int(pawn and tf in (3, 4) and tr == 4),
                    int(
                        pawn
                        and bool(
                            board.pawns
                            & board.occupied_co[us]
                            & board.attackers_mask(us, dst)
                        )
                    ),
                    pinned,
                    en_passant,
                    int(board.castling_rights != rights_before),
                    (board.pawns & enemy & chess.BB_KING_ATTACKS[enemy_king]).bit_count(),
                    (attack & OPP_HALF[us]).bit_count(),
                ]
            )
        finally:
            board.pop()
    return rows


def tactical_values(board, moves):
    """Valor posicional tras la respuesta más exigente, con estimación de recaptura.

    Se usa como un rasgo graduado cuya influencia se ajusta con partidas personales.
    """
    us = board.turn
    sign = 1 if us else -1
    values = []
    for move in moves:
        board.push(move)
        try:
            worst = None
            for reply in list(board.legal_moves):
                board.push(reply)
                try:
                    value = sign * evaluate(board)
                    if board.is_check() and not any(board.legal_moves):
                        value = -2000
                    else:
                        target = board.piece_type_at(reply.to_square)
                        if target != chess.KING and board.is_attacked_by(
                            us, reply.to_square
                        ):
                            value += 100 * exchange(board, reply.to_square, us, target)
                    worst = value if worst is None else min(worst, value)
                finally:
                    board.pop()
            if worst is None:
                worst = 2000 if board.is_check() else 0
            values.append(worst)
        finally:
            board.pop()
    best = max(values)
    return [max(-5.0, (v - best) / 100) for v in values]
