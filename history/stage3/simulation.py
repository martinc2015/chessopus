"""Simulaciones con protocolo congelado, semillas por bando y evidencia por partida."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import sqlite3
import time

import chess
import chess.engine

from engine.personal import PersonalEngine
from engine.probe import executable
from engine.style_features import phase
from game.state import game_outcome
from history.archive import digest, write_json
from . import MODELS, OUT
from .audit import context, database

FILE = OUT / "simulations.sqlite3"
MAX_PLY = 300
NODES = 8000
LEGACY_CONTROL = "70494e4d92fd6a8828b6d6c57e4dbbf175f37bfa499869a86d22c046a40deb0b"


def positions():
    """Prefijos reales, con historial para repetición, del último tramo cronológico."""
    groups = defaultdict(list)
    with database() as db:
        ids = [row[0] for row in db.execute(
            "SELECT id FROM games WHERE result!='unfinished' ORDER BY end_time DESC,id DESC LIMIT 130")]
        for ident in ids:
            initial = db.execute("SELECT initial_fen FROM games WHERE id=?", (ident,)).fetchone()[0]
            board = chess.Board(initial)
            prefix, seen = [], set()
            for own, uci in db.execute("SELECT own,uci FROM moves WHERE game_id=? ORDER BY ply", (ident,)):
                stage = phase(board)
                if own and stage not in seen and 8 <= len(prefix) and not game_outcome(board):
                    groups[stage].append(dict(game=ident, initial=initial, prefix=" ".join(prefix),
                                              fen=board.fen(), phase=stage, material=context(board)))
                    seen.add(stage)
                board.push_uci(uci)
                prefix.append(uci)
    return groups


@lru_cache(maxsize=4)
def player(path):
    if path.endswith(".zip"):
        return PersonalEngine(path)
    from .model import Candidate
    return Candidate.load(path)


@lru_cache(maxsize=4096)
def distribution(path, fen, previous):
    # Estas políticas son función de FEN y la jugada previa. El tablero de la
    # simulación conserva el historial completo para adjudicar repeticiones.
    board = chess.Board(fen)
    moves, probabilities, _ = player(path).probabilities(board, previous=previous)
    return tuple(moves), tuple(probabilities)


def match(task):
    pid, spec, paths, start = task
    board = chess.Board(start["initial"] if start else chess.STARTING_FEN)
    if start:
        for uci in start["prefix"].split():
            board.push_uci(uci)
    start_ply = len(board.move_stack)
    clone_side = bool(spec["white"])
    engines = {clone_side: paths["model"], not clone_side: paths.get(spec["opponent"])}
    rng = {True: random.Random(spec["seed"] * 2), False: random.Random(spec["seed"] * 2 + 1)}
    counts = Counter()
    rival = None
    try:
        if spec["opponent"] == "stockfish":
            rival = chess.engine.SimpleEngine.popen_uci(executable(), timeout=30)
            if rival.id["name"] != "Stockfish 19":
                raise ValueError(rival.id)
            rival.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": spec["elo"]})
        while (outcome := game_outcome(board)) is None and len(board.move_stack) - start_ply < MAX_PLY:
            path = engines[board.turn]
            if path is None:
                move = rival.play(board, chess.engine.Limit(nodes=NODES)).move
            else:
                moves, p = distribution(path, board.fen(), board.peek() if board.move_stack else None)
                move = rng[board.turn].choices(moves, weights=p)[0]
                if board.turn == clone_side or spec["opponent"] == "self":
                    stage = phase(board)
                    key = (stage, *context(board))
                    capture = board.is_capture(move)
                    check = board.gives_check(move)
                    piece = board.piece_type_at(move.from_square)
                    victim = board.piece_type_at(move.to_square) or (chess.PAWN if capture else 0)
                    counts[key + ("n",)] += 1
                    counts[key + ("capture",)] += capture
                    counts[key + ("check",)] += check
                    counts[key + ("capture_available",)] += capture or any(map(board.is_capture, moves))
                    counts[key + ("check_available",)] += check or any(map(board.gives_check, moves))
                    counts[key + (f"piece_{piece}",)] += 1
                    if victim:
                        counts[key + (f"takes_{piece}_{victim}",)] += 1
                    counts[key + ("castles",)] += board.is_castling(move)
                    counts[key + ("promotions",)] += bool(move.promotion)
            if not board.is_legal(move):
                raise ValueError(f"Jugada ilegal {move} en {board.fen()}")
            board.push(move)
    finally:
        if rival:
            rival.quit()
    return pid, dict(result=outcome.result() if outcome else "*", plies=len(board.move_stack) - start_ply,
        termination=outcome.termination.name if outcome else "max_ply",
        uci=" ".join(m.uci() for m in board.move_stack[start_ply:]),
        behavior=[[*k, n] for k, n in counts.items()])


def specs(total, starts, legacy=False):
    # Orden intercalado para obtener evidencia de todas las condiciones al pausar.
    opponents = ("self", "v2", "self", "v3", "self", "stage2", "stockfish", "self", "stockfish", "v1")
    for i in range(total):
        pair, side = divmod(i, 2)
        opponent = opponents[pair % len(opponents)]
        elo_mix = pair // 5 if legacy else pair // len(opponents) * 2 + (pair % len(opponents) == 8)
        elo = (1320, 1500, 1800, 2200)[elo_mix % 4] if opponent == "stockfish" else None
        stage = (pair // len(opponents) - 1) % 3
        choices = starts[stage]
        start = choices[(pair * 17) % len(choices)] if pair % 5 in (1, 3) else None
        seed = 320000 + (i if opponent == "self" else pair)
        yield dict(seed=seed, white=bool(side), opponent=opponent, elo=elo, start=start)


def schema(db):
    db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS protocols (name TEXT PRIMARY KEY, signature TEXT, manifest TEXT);
        CREATE TABLE IF NOT EXISTS games (
          run TEXT, task INTEGER, specification TEXT, result TEXT,
          PRIMARY KEY(run, task));
    """)


@contextmanager
def run_lock(name):
    path = OUT / ("sim-" + digest(name.encode())[:16] + ".lock")
    with path.open("a+b") as file:
        file.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(name, model, total, workers, deadline, status):
    with run_lock(name):
        run_locked(name, model, total, workers, deadline, status)


def run_locked(name, model, total, workers, deadline, status):
    paths = {k: str(p.resolve()) for k, p in MODELS.items()}
    paths.update(model=str(model.resolve()), self=str(model.resolve()), v1=str((MODELS["v2"].parents[2]/"clone.zip").resolve()))
    manifest = dict(models={k: digest(Path(p).read_bytes()) for k, p in paths.items()}, games=total,
        stockfish=digest(Path(executable()).read_bytes()), nodes=NODES, cap=MAX_PLY,
        program=digest(Path(__file__).read_bytes()))
    with sqlite3.connect(FILE) as db:
        schema(db)
        old = db.execute("SELECT signature,manifest FROM protocols WHERE name=?", (name,)).fetchone()
        # El primer control quedó registrado con la asignación de Elo de dos niveles.
        legacy = bool(old and name == "stage2-control" and json.loads(old[1])["program"] == LEGACY_CONTROL)
        if legacy:
            manifest["program"] = json.loads(old[1])["program"]
        all_specs = list(specs(total, positions(), legacy=legacy))
        manifest["positions"] = digest(json.dumps(all_specs, sort_keys=True).encode())
        signature = digest(json.dumps(manifest, sort_keys=True).encode())
        if old and old[0] != signature:
            raise ValueError(f"El protocolo {name} cambió. Usá otro nombre de corrida.")
        db.execute("INSERT OR IGNORE INTO protocols VALUES (?,?,?)", (name, signature, json.dumps(manifest)))
        db.commit()
        done = {row[0] for row in db.execute("SELECT task FROM games WHERE run=?", (name,))}
        todo = iter((i, {k: v for k, v in spec.items() if k != "start"}, paths, spec["start"])
                    for i, spec in enumerate(all_specs) if i not in done)
        started, previous, errors = time.time(), len(done), []
        status(dict(run=name, completed=len(done), target=total, per_minute=0, errors=[]))
        if len(done) == total:
            return
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {}

            def submit():
                if time.time() < deadline and (task := next(todo, None)) is not None:
                    pending[pool.submit(match, task)] = task

            for _ in range(workers * 2):
                submit()
            while pending:
                completed, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                for future in completed:
                    task = pending.pop(future)
                    try:
                        i, record = future.result()
                    except Exception as exc:
                        errors.append(dict(task=task[0], error=repr(exc)))
                        print(errors[-1], flush=True)
                    else:
                        db.execute("INSERT OR IGNORE INTO games VALUES (?,?,?,?)",
                                   (name, i, json.dumps(all_specs[i]), json.dumps(record)))
                        done.add(i)
                    if len(errors) < 12:
                        submit()
                db.commit()
                status(dict(run=name, completed=len(done), target=total,
                    per_minute=60 * (len(done) - previous) / max(1, time.time() - started),
                    errors=errors[-12:]))


def summary():
    groups = defaultdict(lambda: [Counter(), Counter()])
    with sqlite3.connect(FILE) as db:
        schema(db)
        manifest = {name: json.loads(value) for name, value in db.execute("SELECT name,manifest FROM protocols")}
        for name, spec, record in db.execute("SELECT run,specification,result FROM games"):
            spec, record = json.loads(spec), json.loads(record)
            key = (name, spec["opponent"], spec["elo"], spec["start"]["phase"] if spec["start"] else None)
            results, behavior = groups[key]
            results["n"] += 1
            results[record["termination"]] += 1
            if record["result"] != "*":
                results["scored"] += 1
                results["points"] += 0.5 if record["result"] == "1/2-1/2" else float(
                    (record["result"] == "1-0") == spec["white"])
            behavior.update({tuple(row[:-1]): row[-1] for row in record["behavior"]})
    report = dict(protocols=manifest, groups=[dict(run=k[0], opponent=k[1], elo=k[2], start_phase=k[3],
        results=v[0], behavior=[[*key, n] for key, n in v[1].items()]) for k, v in groups.items()])
    write_json(OUT / "simulation-summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="stage2-control")
    parser.add_argument("--model", type=type(OUT), default=MODELS["stage2"])
    parser.add_argument("--games", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--hours", type=float, default=7)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if not args.summary:
        run(args.name, args.model, args.games, args.workers, time.time() + args.hours * 3600,
            lambda value: write_json(OUT / "simulation-state.json", {**value, "pid": os.getpid(), "updated_at": time.time()}))
    summary()


if __name__ == "__main__":
    main()
