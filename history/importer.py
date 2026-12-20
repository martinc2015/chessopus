"""Cruza los PGN originales con los metadatos mensuales y reproduce la línea principal."""

from collections import defaultdict
import argparse
import gzip
import io
import json
from pathlib import Path
import sqlite3

import chess.pgn

from .archive import download

USER = "nk_martin"
ROOT = Path(__file__).resolve().parents[1] / "data" / USER
SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS archives(month TEXT PRIMARY KEY, checksum TEXT, records INTEGER, variants INTEGER);
CREATE TABLE IF NOT EXISTS games(
 id TEXT PRIMARY KEY, url TEXT UNIQUE, end_time INTEGER, color TEXT, opponent TEXT,
 rating INTEGER, opponent_rating INTEGER, rated INTEGER, mode TEXT, control TEXT,
 result TEXT, termination TEXT, eco TEXT, opening TEXT, initial_fen TEXT);
CREATE TABLE IF NOT EXISTS sources(month TEXT, game_id TEXT REFERENCES games(id),
 PRIMARY KEY(month,game_id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS moves(
 game_id TEXT REFERENCES games(id) ON DELETE CASCADE, ply INTEGER, own INTEGER, fen TEXT,
 uci TEXT, san TEXT, PRIMARY KEY(game_id,ply)) WITHOUT ROWID;
"""


def read_month(root, month, user):
    games = json.loads(
        gzip.decompress((root / "metadata" / (month + ".json.gz")).read_bytes())
    )["games"]
    indexed = defaultdict(list)
    for game in games:
        headers = chess.pgn.read_headers(io.StringIO(game["pgn"]))
        indexed[headers["Link"]].append((game, headers))
    variants = 0
    with (root / "pgn" / (month + ".pgn")).open(encoding="utf-8-sig") as stream:
        while True:
            start = stream.tell()
            headers = chess.pgn.read_headers(stream)
            if headers is None:
                break
            matches = indexed.get(headers["Link"])
            if not matches:
                raise ValueError(f"{month}: PGN sin metadatos {headers['Link']}")
            meta, original_headers = matches.pop()
            if meta["rules"] != "chess":
                variants += 1
                continue
            stream.seek(start)
            game = chess.pgn.read_game(stream)
            if (
                game.errors
                or type(game.board()) is not chess.Board
                or game.board().chess960
            ):
                raise ValueError(f"PGN estándar inválido: {meta['url']}")
            colors = [
                c
                for c in ("white", "black")
                if meta[c]["username"].casefold() == user.casefold()
            ]
            # Los nombres PGN son históricos; la API conserva la identidad actual por color.
            if len(colors) != 1 or any(
                headers[key] != original_headers[key]
                for key in ("White", "Black", "Result")
            ):
                raise ValueError(f"Jugadores inconsistentes: {meta['url']}")
            (color,) = colors
            mine = meta[color]
            other = meta["black" if color == "white" else "white"]
            result = {
                "*": "unfinished",
                "1/2-1/2": "draw",
                "1-0": "win" if color == "white" else "loss",
                "0-1": "loss" if color == "white" else "win",
            }[headers["Result"]]
            board = game.board()
            ident = meta.get("uuid") or meta["url"]
            opening = (
                headers.get("ECOUrl", meta.get("eco", "")).split("/openings/")[-1]
                or "Sin clasificar"
            )
            row = (
                ident,
                meta["url"],
                meta["end_time"],
                color,
                other["username"],
                mine.get("rating"),
                other.get("rating"),
                meta["rated"],
                meta["time_class"],
                meta["time_control"],
                result,
                mine["result"],
                headers.get("ECO", "?"),
                opening,
                board.fen(),
            )
            moves = []
            for ply, move in enumerate(game.mainline_moves(), 1):
                if not board.is_legal(move):
                    raise ValueError(f"Jugada ilegal: {ident} {ply}")
                moves.append(
                    (
                        ident,
                        ply,
                        int(board.turn == (color == "white")),
                        board.fen(),
                        move.uci(),
                        board.san(move),
                    )
                )
                board.push(move)
            # La API puede dar contadores PGN distintos, especialmente tras un mate.
            if board.epd() != chess.Board(meta["fen"]).epd():
                raise ValueError(f"Posición final inconsistente: {meta['url']}")
            yield row, moves
    if any(indexed.values()):
        raise ValueError(f"{month}: faltan partidas en el PGN")
    return len(games), variants


def ingest(db, root, manifest, user=USER):
    db.executescript(SCHEMA)
    changed = 0
    with db:
        for month, entry in sorted(manifest.items()):
            signature = entry["json"]["sha256"] + entry["pgn"]["sha256"]
            if db.execute(
                "SELECT 1 FROM archives WHERE month=? AND checksum=?",
                (month, signature),
            ).fetchone():
                continue
            db.execute("DELETE FROM sources WHERE month=?", (month,))
            iterator = read_month(root, month, user)
            while True:
                try:
                    row, moves = next(iterator)
                except StopIteration as end:
                    records, variants = end.value
                    break
                db.execute(
                    "INSERT OR REPLACE INTO games VALUES ("
                    + ",".join("?" * len(row))
                    + ")",
                    row,
                )
                db.executemany("INSERT INTO moves VALUES (?,?,?,?,?,?)", moves)
                db.execute(
                    "INSERT OR IGNORE INTO sources VALUES (?,?)", (month, row[0])
                )
            db.execute(
                "INSERT OR REPLACE INTO archives VALUES (?,?,?,?)",
                (month, signature, records, variants),
            )
            changed += 1
        db.execute("DELETE FROM games WHERE id NOT IN (SELECT game_id FROM sources)")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recheck",
        action="store_true",
        help="revalidar también meses cerrados por ETag",
    )
    args = parser.parse_args()
    manifest = download(USER, ROOT, args.recheck)
    with sqlite3.connect(ROOT / "history.sqlite3") as db:
        print("Meses procesados:", ingest(db, ROOT, manifest))
        from .report import history_report

        history_report(db, ROOT)


if __name__ == "__main__":
    main()
