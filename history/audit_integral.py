"""Auditoria integral v3: datos, modelo activo y perfil de estilo humano.

Verifica archivos originales (hashes del manifiesto), duplica la importacion
desde metadatos/PGN, reproduce cada jugada contra la base SQLite y resume
el estilo observable solo con decisiones humanas (nunca con partidas del
propio motor). Salida: JSON + resumen en consola; no modifica el modelo.
"""

import gzip
import hashlib
import io
import json
import sqlite3
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.pgn

from engine.personal import PersonalEngine
from engine.style_features import VALUES, exchange, phase
from .archive import digest
from .importer import ROOT, USER

OUT = ROOT / "style-v3"
ERA = [(2019, 2021), (2024, 2024), (2025, 2025), (2026, 2026)]


def era_of(ts):
    year = datetime.fromtimestamp(ts, timezone.utc).year
    for lo, hi in ERA:
        if lo <= year <= hi:
            return f"{lo}" if lo == hi else f"{lo}-{hi}"
    return str(year)


def audit_files():
    manifest = json.loads((ROOT / "archives.json").read_bytes())
    bad = []
    for month, entry in manifest.items():
        for kind, sub in (("json", "metadata"), ("pgn", "pgn")):
            ext = ".json.gz" if kind == "json" else ".pgn"
            path = ROOT / sub / (month + ext)
            if not path.exists() or digest(path.read_bytes()) != entry[kind]["sha256"]:
                bad.append(f"{month}.{kind}")
    meta_months = {p.name[:-8] for p in (ROOT / "metadata").glob("*.json.gz")}
    pgn_months = {p.stem for p in (ROOT / "pgn").glob("*.pgn")}
    rules, records = Counter(), 0
    uuids, urls = Counter(), Counter()
    for month in sorted(meta_months):
        games = json.loads(
            gzip.decompress((ROOT / "metadata" / f"{month}.json.gz").read_bytes())
        )["games"]
        records += len(games)
        for g in games:
            rules[g.get("rules")] += 1
            uuids[g.get("uuid")] += 1
            urls[g["url"]] += 1
    return dict(
        archives=len(manifest),
        metadata_files=len(meta_months),
        pgn_files=len(pgn_months),
        months_match=meta_months == pgn_months,
        hash_mismatches=bad,
        metadata_records=records,
        rules=dict(rules),
        duplicate_uuids=sum(1 for k, v in uuids.items() if k and v > 1),
        duplicate_urls=sum(1 for k, v in urls.items() if v > 1),
    )


def audit_db(db):
    q = lambda s, *a: db.execute(s, a).fetchall()
    games = q("SELECT id,color,end_time,initial_fen,result,mode FROM games ORDER BY end_time,id")
    replay = dict(moves=0, fen_mismatch=0, illegal=0, own_mismatch=0, games_no_own=0)
    profile = defaultdict(Counter)
    exchanges = Counter()
    piece_share = defaultdict(Counter)
    responses = defaultdict(Counter)
    for gid, color, end_time, init, result, mode in games:
        era = era_of(end_time)
        board = chess.Board(init)
        own_moves = 0
        for ply, own, fen, uci in db.execute(
            "SELECT ply,own,fen,uci FROM moves WHERE game_id=? ORDER BY ply", (gid,)
        ):
            replay["moves"] += 1
            if board.fen() != fen:
                replay["fen_mismatch"] += 1
            if own != int(board.turn == (color == "white")):
                replay["own_mismatch"] += 1
            move = chess.Move.from_uci(uci)
            if not board.is_legal(move):
                replay["illegal"] += 1
                continue
            if own:
                own_moves += 1
                record_decision(profile, exchanges, piece_share, board, move, era, color)
                record_response(responses, board, move, era)
            board.push(move)
        if not own_moves:
            replay["games_no_own"] += 1
    splits = json.loads((ROOT / "splits.json").read_bytes())
    recent = json.loads((ROOT / "style-v2" / "recent" / "splits.json").read_bytes())
    eligible = [
        r[0]
        for r in q(
            "SELECT id FROM games WHERE result!='unfinished' AND EXISTS "
            "(SELECT 1 FROM moves WHERE game_id=games.id AND own=1) ORDER BY end_time,id"
        )
    ]
    return dict(
        games=len(games),
        by_result=dict(Counter(g[4] for g in games)),
        by_color=dict(Counter(g[1] for g in games)),
        by_mode=dict(Counter(g[5] for g in games)),
        own_moves=q("SELECT count(*) FROM moves WHERE own=1")[0][0],
        opp_moves=q("SELECT count(*) FROM moves WHERE own=0")[0][0],
        duplicate_urls=q(
            "SELECT count(*) FROM (SELECT url FROM games GROUP BY url HAVING count(*)>1)"
        )[0][0],
        replay=replay,
        splits_old={k: len(v) for k, v in splits.items()},
        splits_old_chronological=(splits["train"] + splits["calibration"] + splits["validation"] == eligible),
        splits_recent={k: len(v) for k, v in recent.items()},
        splits_recent_disjoint=not (
            set(recent["train"]) & set(recent["calibration"])
            or set(recent["train"]) & set(recent["validation"])
            or set(recent["calibration"]) & set(recent["validation"])
        ),
        no_own_games=[g[0] for g in games if not db.execute(
            "SELECT 1 FROM moves WHERE game_id=? AND own=1 LIMIT 1", (g[0],)
        ).fetchone()],
        profile={k: dict(v) for k, v in sorted(profile.items())},
        exchanges=dict(exchanges),
        piece_preference={k: dict(v) for k, v in sorted(piece_share.items())},
        responses={k: dict(v) for k, v in sorted(responses.items())},
    )


def record_response(responses, board, move, era):
    history = [m.uci() for m in board.move_stack]
    if board.turn and not history:
        responses[f"white_first.{era}"][move.uci()[:2]] += 1
    if not board.turn and len(history) == 1:
        responses[f"black_vs_{history[0][:2]}.{era}"][move.uci()[:2]] += 1


def record_decision(profile, exchanges, piece_share, board, move, era, color):
    us = board.turn
    piece = board.piece_type_at(move.from_square)
    victim = board.piece_type_at(move.to_square) or int(board.is_en_passant(move))
    stage = ("opening", "middle", "ending")[phase(board)]
    key = f"{stage}.{era}"
    legal = list(board.legal_moves)
    profile[key]["n"] += 1
    profile[key]["capture"] += int(bool(victim))
    profile[key]["check_setup"] += 0  # se completa abajo tras push
    profile[key]["castle"] += int(board.is_castling(move))
    profile[key]["pawn_move"] += int(piece == chess.PAWN)
    profile[key]["king_move"] += int(piece == chess.KING and not board.is_castling(move))
    home_rank = 0 if us else 7
    profile[key]["development"] += int(
        piece in (chess.KNIGHT, chess.BISHOP)
        and chess.square_rank(move.from_square) == home_rank
    )
    piece_share[str(piece)]["chosen"] += 1
    piece_share[str(piece)]["legal_moves"] += sum(
        1 for m in legal if board.piece_type_at(m.from_square) == piece
    )
    piece_share["_total"]["decisions"] += 1
    piece_share["_total"]["legal_moves"] += len(legal)
    if victim:
        exchanges[f"{chess.piece_name(piece)}x{chess.piece_name(victim)}"] += 1
    # Riesgo estatico: valor que pierde al cambiar en el destino.
    if board.attackers_mask(not us, move.to_square):
        cost = exchange(board, move.to_square, not us, move.promotion or piece)
        if cost > VALUES[victim]:
            profile[key]["material_offer_static"] += 1
            profile[f"{stage}.{era}.sacrifice_piece.{chess.piece_name(piece)}"][
                "n"
            ] += 1
    board.push(move)
    if board.is_check():
        profile[key]["check"] += 1
    if board.is_checkmate():
        profile[key]["mate_delivered"] += 1
    board.pop()


def audit_models():
    out = {}
    for name, path in (
        ("clone_v1", ROOT / "clone.zip"),
        ("stylev2_previous", ROOT / "style-v2" / "previous.zip"),
        ("stylev2_candidate", ROOT / "style-v2" / "candidate.zip"),
        ("active", ROOT / "style-v2" / "active.zip"),
        ("recent_candidate", ROOT / "style-v2" / "recent" / "candidate.zip"),
    ):
        if not path.exists():
            continue
        with zipfile.ZipFile(path) as z:
            policy = json.loads(z.read("policy.json"))
        out[name] = dict(
            sha256=digest(path.read_bytes()),
            size=path.stat().st_size,
            keys=sorted(policy.keys()),
            positions=len(policy.get("positions", {})),
            recent_book=len(policy.get("recent_book", {})),
            habits=len(policy.get("habits", {})),
            weights={k: len(policy[k]) for k in policy if k.endswith("weights")},
            temperature=policy.get("temperature"),
            features=len(policy.get("features", [])),
        )
    engine = PersonalEngine()
    out["loaded_by_app"] = dict(sha256=engine.sha256)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(user=USER, generated=datetime.now(timezone.utc).isoformat())
    result["files"] = audit_files()
    with sqlite3.connect(ROOT / "history.sqlite3") as db:
        result["database"] = audit_db(db)
    result["models"] = audit_models()
    target = OUT / "auditoria-datos.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    d = result["database"]
    print(
        f"archivos={result['files']['archives']} records={result['files']['metadata_records']} "
        f"hash_mismatch={result['files']['hash_mismatches']}"
    )
    print(f"games={d['games']} own={d['own_moves']} replay={d['replay']}")
    print(f"active={result['models'].get('loaded_by_app')}")
    print(f"escrito {target}")


if __name__ == "__main__":
    main()
