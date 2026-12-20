"""Partidas pareadas, resultados compactos y checkpoints SQLite."""

from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing, contextmanager
from functools import lru_cache
import array
import json
import multiprocessing
import os
import random
import sqlite3
import threading
import time
import zlib

import chess.engine

from engine.personal import PersonalEngine
from engine.probe import executable
from engine.style_features import phase
from game.state import game_outcome
from history.archive import digest
from .policy import Candidate

MAX_PLIES = 300
NODES = 8000
ELOS = (1320, 1500, 1800, 2200)


def spec(task, starts):
    block, slot = divmod(task, 20)
    if slot < 12:
        pair, side = divmod(slot, 2)
        group = block * 8 + pair
        opponent = "directo"
        white, black = ("stable", "candidate") if side else ("candidate", "stable")
        elo = None
    else:
        batch, index = divmod(slot-12, 4)
        arm, side = divmod(index, 2)
        group = block * 8 + 6 + batch
        opponent = ("v1", "v2", "v3")[block % 3] if batch == 0 else "stockfish"
        white, black = ("stable" if arm == 0 else "candidate", opponent)
        if side:
            white, black = black, white
        elo = ELOS[block % 4] if batch else None
    start = None
    if group % 5 in (1, 3):
        choices = starts[str((group // 5) % 3)]
        start = choices[(group * 17) % len(choices)]
    return group, opponent, elo, white, black, start


def init_worker(paths, checkpoint, starts):
    global engines, start_set
    # Si el supervisor tiene que recuperar un runner caído, sus obreros salen también.
    parent = multiprocessing.parent_process()
    if parent is not None:
        def watch_parent():
            parent.join()
            os._exit(75)
        threading.Thread(target=watch_parent, daemon=True).start()
    engines = {name: PersonalEngine(path) for name, path in paths.items()}
    engines["candidate"] = Candidate(paths["stable"], checkpoint)
    start_set = starts


@lru_cache(maxsize=3072)
def distribution(name, fen, previous):
    moves, p, _ = engines[name].probabilities(chess.Board(fen), previous=previous)
    return tuple(moves), tuple(p)


def match(task):
    group, opponent, elo, white, black, start = spec(task, start_set)
    board = chess.Board(start["initial"] if start else chess.STARTING_FEN)
    if start:
        for uci in start["prefix"].split():
            board.push_uci(uci)
    players = {True: white, False: black}
    rng = {side: random.Random(50_000_000 + 2*group + int(side)) for side in players}
    moves_played = array.array("H")
    counts = Counter()
    rival = None
    try:
        if opponent == "stockfish":
            rival = chess.engine.SimpleEngine.popen_uci(executable(), timeout=30)
            if rival.id["name"] != "Stockfish 19":
                raise ValueError(rival.id)
            rival.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": elo})
        while (outcome := game_outcome(board)) is None and len(moves_played) < MAX_PLIES:
            name = players[board.turn]
            if name == "stockfish":
                move = rival.play(board, chess.engine.Limit(nodes=NODES)).move
            else:
                moves, p = distribution(name, board.fen(), board.peek() if board.move_stack else None)
                move = rng[board.turn].choices(moves, weights=p)[0]
                if name in ("candidate", "stable"):
                    prefix = f"{name}/{phase(board)}"
                    capture, check = board.is_capture(move), board.gives_check(move)
                    for key, value in (
                        ("n", 1), ("captures", capture), ("checks", check),
                        ("capture_opportunities", capture or any(map(board.is_capture, moves))),
                        ("check_opportunities", check or any(map(board.gives_check, moves))),
                        ("rook_trade", capture and board.piece_type_at(move.from_square) == chess.ROOK
                         and board.piece_type_at(move.to_square) == chess.ROOK),
                    ):
                        if value:
                            counts[f"{prefix}/{key}"] += value
            if not board.is_legal(move):
                raise ValueError(f"Jugada ilegal {move}")
            moves_played.append(move.from_square | (move.to_square << 6) | ((move.promotion or 0) << 12))
            board.push(move)
    finally:
        if rival:
            rival.quit()
    result = 3 if not outcome else 1 if outcome.winner is None else 2 if outcome.winner else 0
    return task, result, outcome.termination.name if outcome else "max_plies", len(moves_played), (
        zlib.compress(moves_played.tobytes(), 1)), zlib.compress(json.dumps(counts, separators=(",", ":")).encode(), 1)


@contextmanager
def lock(path):
    with path.open("a+b") as fh:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def schema(db, manifest):
    db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA wal_autocheckpoint=512;
        CREATE TABLE IF NOT EXISTS protocol (id INTEGER PRIMARY KEY CHECK(id=1), signature TEXT, manifest TEXT);
        CREATE TABLE IF NOT EXISTS games (
            task INTEGER PRIMARY KEY, result INTEGER, termination TEXT, plies INTEGER,
            trajectory BLOB NOT NULL, behavior BLOB NOT NULL);
    """)
    payload = json.dumps(manifest, sort_keys=True)
    sha = digest(payload.encode())
    with db:
        db.execute("INSERT OR IGNORE INTO protocol VALUES (1,?,?)", (sha, payload))
        if db.execute("SELECT signature,manifest FROM protocol").fetchone() != (sha, payload):
            raise ValueError("El protocolo firmado de las simulaciones cambió")


def run(db_file, manifest, starts, paths, checkpoint, workers, status, pause, limit=None):
    total = manifest["target"]
    with closing(sqlite3.connect(db_file)) as db:
        schema(db, manifest)
        done = {row[0] for row in db.execute("SELECT task FROM games")}
        if any(not 0 <= task < total for task in done):
            raise ValueError("Checkpoint fuera del protocolo")
        pending, rows = {}, []
        started = time.monotonic()
        last = started
        rate = deque([(started, len(done))])
        ids = iter(i for i in range(total) if i not in done)
        budget = total if limit is None else min(total, len(done)+limit)
        remaining = budget - len(done)
        failed = exhausted = None
        status(completed=len(done), per_minute=0, eta_s=None, pending=0)
        if remaining and not pause():
            with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(paths, checkpoint, starts)) as pool:
                while remaining or pending:
                    while not failed and not exhausted and remaining and len(pending) < 2*workers and not pause():
                        task = next(ids, None)
                        if task is None:
                            exhausted = True
                            break
                        pending[pool.submit(match, task)] = task
                        remaining -= 1
                    if not pending:
                        break
                    completed, _ = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
                    for future in completed:
                        task = pending.pop(future)
                        try:
                            row = future.result()
                            if row[0] != task:
                                raise ValueError("Identidad de tarea incorrecta")
                            rows.append(row)
                        except Exception as exc:
                            failed = RuntimeError(f"Simulación {task}: {exc}")
                    now = time.monotonic()
                    if len(rows) >= 16 or now-last >= 3 or not pending:
                        stamp = {}
                        if rows:
                            with db:
                                db.executemany("INSERT INTO games VALUES (?,?,?,?,?,?)", rows)
                            done.update(r[0] for r in rows)
                            rows.clear()
                            stamp["checkpoint_at"] = time.time()
                        rate.append((now,len(done)))
                        while len(rate) > 1 and now-rate[1][0] > 180:
                            rate.popleft()
                        speed = 60*(len(done)-rate[0][1])/max(1,now-rate[0][0])
                        status(completed=len(done), per_minute=round(speed,2),
                               eta_s=60*(total-len(done))/speed if speed else None,
                               pending=len(pending), **stamp)
                        last = now
        if failed:
            raise failed
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return len(done)


def summarize(db_file, starts):
    groups, habits = defaultdict(Counter), defaultdict(Counter)
    with closing(sqlite3.connect(db_file.as_uri()+"?mode=ro",uri=True)) as db:
        assert db.execute("PRAGMA quick_check").fetchone() == ("ok",)
        for task, result, termination, plies, behavior in db.execute(
                "SELECT task,result,termination,plies,behavior FROM games ORDER BY task"):
            _, opponent, elo, white, black, start = spec(task, starts)
            for side, arm in ((True, white), (False, black)):
                if arm not in ("stable", "candidate"):
                    continue
                group = f"{opponent}/{elo or '-'}/{start['phase'] if start else 'inicio'}/{arm}"
                groups[group].update(games=1, plies=plies)
                groups[group][termination] += 1
                if result != 3:
                    groups[group].update(scored=1, half_points=1 if result == 1 else 2*int(result == 2*side))
            habits[opponent].update(json.loads(zlib.decompress(behavior)))
    return dict(groups), dict(habits)
