"""Preferencias relativas aprendidas en situaciones semejantes del historial."""
import math
import chess
import numpy as np
from .style_features import FEATURES, phase


def motifs(board, moves):
    stage = phase(board)
    us = board.turn
    king = board.king(us)
    pawns = board.pawns & board.occupied_co[us]
    for m in moves:
        src, dst = m.from_square, m.to_square
        piece = board.piece_type_at(src)
        victim = board.piece_type_at(dst) or int(board.is_en_passant(m))
        file = chess.square_file(dst)
        wing = file // 3
        structure = int(bool(pawns & chess.BB_FILES[file]))
        yield (f"{int(us)}.{stage}.{piece}.{src}.{dst}",
               f"{stage}.{piece}.{dst}.{victim}.{structure}",
               f"{stage}.{piece}.{wing}.{chess.square_file(king)//3}.{victim}")


def design(base, raw, loss, rows, board, moves, prefs):
    habits = [[prefs.get(k, 0.) for k in keys] for keys in motifs(board, moves)]
    return np.column_stack((base-base.max(), raw-raw.max(), np.log1p(loss/50),
                            habits, flags(rows)))


def design_extended(base, raw, loss, rows, board, moves, prefs):
    """design mas interacciones de la perdida tactica con el tipo de jugada.

    Permite que la tolerancia al error dependa de capturar, dar jaque,
    entregar material, desarrollar o mover peones, no solo de su magnitud.
    """
    result = design(base, raw, loss, rows, board, moves, prefs)
    ll = np.log1p(loss / 50)
    fl = flags(rows)
    extra = np.column_stack((
        loss >= 100,
        loss >= 200,
        ll * fl[:, 3],
        ll * fl[:, 0],
        ll * fl[:, 2],
        ll * fl[:, 5],
        ll * fl[:, 8],
        ll * fl[:, 9],
    ))
    return np.column_stack((result, extra))


def flags(rows):
    col = lambda name: rows[:, FEATURES.index(name)]
    return np.column_stack((col("check"), col("attacks_king")>0,
        col("material_offer"), col("victim")>0, col("recapture"), col("development"),
        col("passed_pawn"), col("doubled_pawn"), col("piece")==1,
        (col("victim")>0) & (np.take([0,1,3,3,5,9,20],col("piece")) ==
                              np.take([0,1,3,3,5,9,20],col("victim")))))
