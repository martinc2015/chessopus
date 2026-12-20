"""Perfil longitudinal de decisiones humanas y cambios con recaptura real."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json

import chess

from engine.personal import PersonalEngine, position_key
from engine.style_features import FEATURES, phase
from history.archive import write_json
from . import MODELS, OUT
from .audit import context, database


def key_counts(values, minimum=1):
    return [{"category": list(k), "n": v} for k, v in values.most_common() if v >= minimum]


def main():
    starts, first_moves, tabiya = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    transpositions, orders = defaultdict(Counter), defaultdict(Counter)
    opportunities, actions, exchanges, preservation, endings = (Counter() for _ in range(5))
    dates = {}
    initial = chess.Board()
    stage2 = PersonalEngine(MODELS["stage2"])
    with database() as db:
        games = list(db.execute("SELECT id,end_time,color,opening,initial_fen,result FROM games ORDER BY end_time,id"))
        for ident, ts, color, opening, fen, result in games:
            date = datetime.fromtimestamp(ts, timezone.utc)
            year = str(date.year)
            dates[ident] = date.isoformat()
            board = chess.Board(fen)
            moves = list(db.execute("SELECT own,uci FROM moves WHERE game_id=? ORDER BY ply", (ident,)))
            if any(own for own, _ in moves):
                starts[(year, color)][opening] += 1
            for i, (own, uci) in enumerate(moves):
                move = chess.Move.from_uci(uci)
                if own and i <= 1 and fen == chess.STARTING_FEN:
                    preceding = "initial" if not i else moves[0][1]
                    first_moves[(year, color, preceding)][uci] += 1
                if own and 4 <= i <= 13:
                    fen_key = position_key(board.fen())
                    sequence = " ".join(x[1] for x in moves[:i])
                    transpositions[fen_key][sequence] += 1
                    orders[(year, color)][tuple(x[1] for x in moves[:i+1])] += 1
                    tabiya[(color, fen_key)][uci] += 1
                if own:
                    stage = phase(board)
                    family, balance, _ = context(board)
                    matchup = (stage, family, balance, color)
                    available = set()
                    for possible in board.generate_legal_captures():
                        own_piece = board.piece_type_at(possible.from_square)
                        enemy_piece = board.piece_type_at(possible.to_square) or chess.PAWN
                        available.add((chess.piece_name(own_piece), chess.piece_name(enemy_piece)))
                    for own_piece, enemy_piece in available:
                        opportunities[matchup + (own_piece, enemy_piece)] += 1
                    current = board.piece_type_at(move.from_square)
                    if board.is_capture(move):
                        victim = board.piece_type_at(move.to_square) or chess.PAWN
                        pair = chess.piece_name(current), chess.piece_name(victim)
                        actions[matchup + pair] += 1
                        if i+1 < len(moves):
                            next_move = chess.Move.from_uci(moves[i+1][1])
                            if next_move.to_square == move.to_square:
                                exchanges[matchup + pair] += 1
                        if victim == chess.BISHOP and len(board.pieces(chess.BISHOP, not board.turn)) >= 2:
                            preservation[matchup + ("removes_opponent_pair",)] += 1
                    if len(board.pieces(chess.BISHOP, board.turn)) >= 2:
                        preservation[matchup + ("own_pair_available",)] += 1
                        if current == chess.BISHOP:
                            board.push(move)
                            if i+1 < len(moves):
                                reply = chess.Move.from_uci(moves[i+1][1])
                                if reply.to_square == move.to_square and board.is_capture(reply):
                                    preservation[matchup + ("own_pair_lost_next_reply",)] += 1
                            board.pop()
                    if stage == 2:
                        endings[matchup + ("n",)] += 1
                        endings[matchup + ("king",)] += current == chess.KING
                        endings[matchup + ("capture",)] += board.is_capture(move)
                        endings[matchup + ("check",)] += board.gives_check(move)
                        endings[matchup + ("promote",)] += bool(move.promotion)
                board.push(move)
    book_front = {}
    for preceding in ("initial", "e2e4", "d2d4", "g1f3", "c2c4"):
        board = initial.copy()
        if preceding != "initial":
            board.push_uci(preceding)
        legal, p, _ = stage2.probabilities(board)
        book_front[preceding] = {m.uci(): float(value) for m, value in zip(legal, p) if value > .001}
    rows = [dict(stage=k[0], family=k[1], balance=k[2], color=k[3], movement_piece=k[4], captured_piece=k[5],
        opportunities=n, captures=actions[k], immediate_recaptures=exchanges[k],
        rate=actions[k]/n) for k, n in opportunities.most_common()]
    write_json(OUT / "human-profile.json", dict(
        date_from=min(dates.values()), date_to=max(dates.values()),
        yearly_repertoire=[{"year": k[0], "color": k[1], "openings": v.most_common(30)} for k, v in sorted(starts.items())],
        first_moves=[dict(year=k[0], color=k[1], prior=k[2], moves=v) for k, v in sorted(first_moves.items())],
        served_repertoire=book_front, transpositions=[
            dict(fen=k, paths=v.most_common(8), path_count=len(v), moves={c: tabiya[c, k] for c in ("white", "black")})
            for k, v in sorted(transpositions.items(), key=lambda kv: -sum(kv[1].values())) if len(v) > 1],
        opening_sequences=[dict(year=k[0], color=k[1], paths=v.most_common(20)) for k, v in sorted(orders.items())],
        captures_by_opportunity=rows, bishop_pair=key_counts(preservation), endings=key_counts(endings)))


if __name__ == "__main__":
    main()
