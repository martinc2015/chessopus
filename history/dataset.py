"""Ejemplos de decisión por partida completa, ordenados por fecha de finalización."""

import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor

import chess
import numpy as np

from engine.style_features import candidates, tactical_values


def split_games(db):
    ids = [
        r[0]
        for r in db.execute("""SELECT id FROM games WHERE result!='unfinished'
        AND EXISTS (SELECT 1 FROM moves WHERE game_id=games.id AND own=1)
        ORDER BY end_time,id""")
    ]
    a, b = len(ids) * 75 // 100, len(ids) * 85 // 100
    return {"train": ids[:a], "calibration": ids[a:b], "validation": ids[b:]}


def decisions(db, ident):
    return db.execute(
        """SELECT m.fen,m.uci,p.uci FROM moves m LEFT JOIN moves p
        ON p.game_id=m.game_id AND p.ply=m.ply-1 WHERE m.game_id=? AND m.own=1 ORDER BY m.ply""",
        (ident,),
    )


def build_chunk(task):
    database, names, path, tactical, probe = task
    rows, chosen, sizes, values, losses = [], [], [], [], []
    with sqlite3.connect(database) as db:
        for name in names:
            for fen, uci, prev in decisions(db, name):
                board = chess.Board(fen)
                moves = list(board.legal_moves)
                chosen.append(moves.index(chess.Move.from_uci(uci)))
                sizes.append(len(moves))
                rows.extend(
                    candidates(
                        board, moves, chess.Move.from_uci(prev) if prev else None
                    )
                )
                if tactical:
                    values.extend(tactical_values(board, moves))
                if probe:
                    from engine.probe import losses as measure

                    losses.extend(measure(board, moves))
    np.savez(
        path,
        X=np.asarray(rows, dtype=np.int16),
        chosen=chosen,
        sizes=sizes,
        tactical=values,
        losses=losses,
    )
    return path


def prepare(root, splits, directory, tactical=False, probe=False):
    jobs = []
    groups = {}
    for name, ids in splits.items():
        paths = []
        for index in range(0, len(ids), 20):
            path = directory / f"{name}-{index}.npz"
            paths.append(path)
            jobs.append(
                (
                    root / "history.sqlite3",
                    ids[index : index + 20],
                    path,
                    tactical,
                    probe,
                )
            )
        groups[name] = paths
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        for index, _ in enumerate(pool.map(build_chunk, jobs), 1):
            if index % 20 == 0:
                print(f"Rasgos {index}/{len(jobs)} bloques", flush=True)
    return groups


def load_group(paths):
    items = {"X": [], "chosen": [], "sizes": []}
    for path in paths:
        with np.load(path) as data:
            for key in items:
                items[key].append(data[key])
    return tuple(np.concatenate(items[key]) for key in items)
