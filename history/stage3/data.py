"""Ventanas cronológicas y extracción comprobable de decisiones propias."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import pickle

import chess
import numpy as np

from engine.personal import position_key
from engine.probe import losses
from engine.style_features import candidates, tactical_values
from history.archive import atomic_write, digest, write_json
from history.dataset import decisions
from . import OUT, V3, V4
from .audit import database
from .model import stage_rows

CACHE = OUT / "cache"


def ledger():
    with database() as db:
        return list(db.execute("""
            SELECT g.id,g.end_time,count(m.ply),g.opening,g.color
            FROM games g JOIN moves m ON m.game_id=g.id AND m.own=1
            WHERE g.result != 'unfinished'
            GROUP BY g.id ORDER BY g.end_time,g.id
        """))


def windows(rows):
    n = len(rows)
    for fold in range(3):
        outer = n - (3 - fold) * 65
        cut = [outer - 120, outer - 60, outer, outer + 65]
        if n != 2115 or any(0 < c < n and rows[c - 1][1] >= rows[c][1] for c in cut):
            raise ValueError("Los cortes congelados deben ser estrictamente cronológicos")
        yield dict(index=fold + 1, train=[0, cut[0]], calibration=cut[:2],
                   selection=cut[1:3], outer=cut[2:])


@lru_cache(maxsize=1)
def stage2_cache():
    path = V4 / "train-rows.npz"
    ids = json.loads((V4.parent / "style-v2/recent/splits.json").read_bytes())["train"]
    dates = ledger()
    if [row[0] for row in dates[:len(ids)]] != ids:
        raise ValueError("El orden de entrenamiento histórico no coincide")
    with np.load(path) as archive:
        base, labels, sizes = (archive[key] for key in ("X", "chosen", "sizes"))
    if len(sizes) != sum(r[2] for r in dates[:len(ids)]) or len(base) != sizes.sum():
        raise ValueError("Caché histórica incompleta")
    return base, labels, sizes, np.r_[0, sizes.cumsum()], np.r_[0, np.cumsum([r[2] for r in dates])]


def cache_game(task):
    index, item, tactical = task
    ident, date, count, opening, color = item
    dest = CACHE / f"{ident}.pkl"
    if dest.exists():
        with dest.open("rb") as fh:
            existing = pickle.load(fh)
        if existing["tactical"] == tactical:
            return ident
    with database() as db:
        db_rows = list(decisions(db, ident))
    old = None
    if index < 1920:
        x, labels, sizes, starts, games = stage2_cache()
        begin, end = games[index:index + 2]
        old = x[starts[begin]:starts[end]], labels[begin:end], sizes[begin:end]
    probe_cache = {}
    if tactical:
        for directory in ("calibration_v2", "validation_v2", "foldc_v2"):
            path = V3 / "cache" / directory / f"{ident}.pkl"
            if path.exists():
                probe_cache = {i: record for i, record in enumerate(pickle.loads(path.read_bytes()))}
                break
    records, offset = [], 0
    for i, (fen, uci, prev) in enumerate(db_rows):
        board = chess.Board(fen)
        if board.turn != (color == "white"):
            raise ValueError(f"Etiqueta del rival en {ident}")
        moves = list(board.legal_moves)
        options = [m.uci() for m in moves]
        actual = options.index(uci)
        previous = chess.Move.from_uci(prev) if prev else None
        if old is None or (index + i) % 31 == 0:
            base = np.asarray(candidates(board, moves, previous), dtype=np.int16)
        if old is not None:
            if (old[1][i], old[2][i]) != (actual, len(moves)):
                raise ValueError(f"Candidatos y etiquetas fuera de orden en {ident}")
            cached = old[0][offset:offset+len(moves)]
            if (index + i) % 31 == 0 and not np.array_equal(base, cached):
                raise ValueError(f"Rasgos históricos incompatibles en {ident}")
            base = cached
        offset += len(moves)
        rows = stage_rows(board, moves, base)
        item = dict(fen=fen, prev=prev, actual=actual, options=options, rows=rows)
        if tactical:
            record = probe_cache.get(i)
            if record is None:
                item.update(loss=losses(board, moves).astype(np.float32),
                            tactical=np.asarray(tactical_values(board, moves), dtype=np.float32))
            else:
                if (record["fen"], record["prev"], record["actual"]) != (fen, prev, uci):
                    raise ValueError(f"Stockfish histórico fuera de orden en {ident}")
                item.update(loss=record["loss"], tactical=record["tactical"])
        records.append(item)
    if len(records) != count:
        raise ValueError(f"SQLite cambió durante la extracción para {ident}")
    atomic_write(dest, pickle.dumps(dict(id=ident, date=date, opening=opening, tactical=tactical, records=records)))
    return ident


def prepare(rows, folds, workers, report):
    first = min(fold["calibration"][0] for fold in folds)
    jobs = [(i, row, i >= first) for i, row in enumerate(rows)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(cache_game, jobs, chunksize=4), 1):
            if n % 25 == 0 or n == len(jobs):
                report(n, len(jobs))


def read_games(rows, section):
    return [pickle.loads((CACHE / f"{r[0]}.pkl").read_bytes()) for r in rows[slice(*section)]]


def arrays(games, tactical=False):
    records = [item for game in games for item in game["records"]]
    result = dict(rows=np.concatenate([r["rows"] for r in records]),
                  sizes=np.asarray([len(r["options"]) for r in records]),
                  chosen=np.asarray([r["actual"] for r in records]),
                  dates=np.repeat([g["date"] for g in games], [len(g["records"]) for g in games]),
                  keys=[position_key(r["fen"]) for r in records], records=records)
    if tactical:
        result.update(loss=np.concatenate([r["loss"] for r in records]),
                      tactical=np.concatenate([r["tactical"] for r in records]))
    return result


def repertoire(games, half):
    recent = max(g["date"] for g in games)
    book, counts = defaultdict(lambda: defaultdict(float)), defaultdict(int)
    for g in games:
        weight = max(0.015, 2 ** ((g["date"] - recent) / (half * 86400)))
        for r in g["records"]:
            key = position_key(r["fen"])
            book[key][r["options"][r["actual"]]] += weight
            counts[key] += 1
    return {key: [counts[key], dict(moves)] for key, moves in book.items()}


def cache_signature():
    files = [Path(__file__), Path(__file__).with_name("model.py"), V4 / "train-rows.npz",
             V4.parent / "history.sqlite3", Path(__file__).resolve().parents[2] / "engine/style_features.py"]
    return {p.name: digest(p.read_bytes()) for p in files}


if __name__ == "__main__":
    import argparse
    import os
    import time

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    workers = parser.parse_args().workers
    provenance = OUT / "cache-provenance.json"
    signature = cache_signature()
    if provenance.exists() and json.loads(provenance.read_bytes()) != signature:
        raise SystemExit("La procedencia de la caché cambió")
    write_json(provenance, signature)
    rows = ledger()
    prepare(rows, list(windows(rows)), workers, lambda n, total: write_json(
        OUT / "extraction-state.json",
        dict(completed=n, target=total, pid=os.getpid(), updated_at=time.time())))
