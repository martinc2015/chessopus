"""Simulacion masiva: modelo final vs si mismo, versiones previas y Stockfish.

Las partidas generadas se guardan como evidencia estadistica de trayectorias
(flag por jugada del clon), nunca como datos de entrenamiento humano.
Reanudable: lee las tareas ya escritas en games.jsonl y continua.
"""

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import chess
import chess.engine
import numpy as np

from engine.habits import flags
from engine.personal import PersonalEngine
from engine.probe import executable
from engine.style_features import FEATURES, candidates, phase
from game.state import game_outcome
from .archive import digest
from .cycles import OUT

MODELS = {
    "final": Path(os.environ.get("CHESSOPUS_FINAL_MODEL", OUT / "final.zip")),
    # Respaldo del activo v2 (style-v2/active.zip ya fue promovido al final)
    "active_v2": Path(
        os.environ.get(
            "CHESSOPUS_ACTIVE_MODEL", OUT / "backups" / "active-cd2d7d865851.zip"
        )
    ),
    "v1": Path(os.environ.get("CHESSOPUS_V1_MODEL", Path(OUT).parent / "clone.zip")),
}
GAMES = OUT / "sim" / "games.jsonl"
MAX_PLY = 300


def specs():
    tasks = []
    index = 0

    def add(kind, n, **kw):
        nonlocal index
        for i in range(n):
            tasks.append(dict(task=index, kind=kind, seed=10000 + index, **kw))
            index += 1

    add("selfplay", 400)
    add("vs_active_v2", 200)
    add("vs_v1", 100)
    for elo, n in ((1500, 120), (1320, 60), (1800, 60), (2200, 60)):
        add("vs_stockfish", n, sf_elo=elo)
    assert len(tasks) == 1000
    return tasks


@lru_cache(maxsize=4)
def engine_for(path):
    engine = PersonalEngine(path)
    return engine


def clone_behavior(board, move):
    previous = board.peek() if board.move_stack else None
    rows = np.asarray(candidates(board, [move], previous))
    fl = flags(rows)[0]
    idx = {n: i for i, n in enumerate(FEATURES)}
    return dict(
        phase=int(phase(board)),
        piece=int(rows[0, idx["piece"]]),
        victim=int(rows[0, idx["victim"]]),
        capture=bool(fl[3]),
        check=bool(fl[0]),
        castle=int(rows[0, idx["castle"]]),
        development=bool(fl[5]),
        recapture=bool(fl[4]),
        material_offer=bool(fl[2]),
        passed=bool(fl[6]),
        doubled=bool(fl[7]),
        pawn=bool(fl[8]),
        equal_capture=bool(fl[9]),
        loss_proxy=float(rows[0, idx["exchange"]]),
    )


def play_clone_game(task, white_path, black_path, label):
    engines = {True: engine_for(white_path), False: engine_for(black_path)}
    engines[True].rng.seed(task["seed"])
    engines[False].rng.seed(task["seed"] + 777)
    board = chess.Board()
    behavior = []
    while (outcome := game_outcome(board)) is None and len(board.move_stack) < MAX_PLY:
        side = board.turn
        decision = engines[side].choose_move(board)
        if decision.move is None:
            break
        behavior.append(clone_behavior(board, decision.move))
        board.push(decision.move)
    outcome = game_outcome(board)
    return dict(
        task=task["task"], kind=task["kind"], label=label,
        white=str(white_path), black=str(black_path),
        result=outcome.result() if outcome else "*",
        termination=outcome.termination.name if outcome else "max_ply",
        ply=len(board.move_stack),
        moves=" ".join(m.uci() for m in board.move_stack),
        behavior=behavior,
    )


def play_vs_stockfish(task):
    clone_white = task["task"] % 2 == 0
    clone = engine_for(str(MODELS["final"]))
    clone.rng.seed(task["seed"])
    board = chess.Board()
    behavior = []
    with chess.engine.SimpleEngine.popen_uci(executable()) as rival:
        if rival.id["name"] != "Stockfish 19":
            raise ValueError("Se requiere Stockfish 19")
        elo = task["sf_elo"]
        rival.configure({"Threads": 1, "Hash": 16,
                         "UCI_LimitStrength": elo < 3200, "UCI_Elo": elo})
        limit = (chess.engine.Limit(nodes=8000) if elo < 3200
                 else chess.engine.Limit(depth=10))
        while (outcome := game_outcome(board)) is None and len(board.move_stack) < MAX_PLY:
            if board.turn == clone_white:
                decision = clone.choose_move(board)
                if decision.move is None:
                    break
                behavior.append(clone_behavior(board, decision.move))
                board.push(decision.move)
            else:
                board.push(rival.play(board, limit).move)
    outcome = game_outcome(board)
    score = None
    if outcome:
        score = 0.5 if outcome.winner is None else float(outcome.winner == clone_white)
    return dict(
        task=task["task"], kind=task["kind"], label=f"sf{task['sf_elo']}",
        clone_color="white" if clone_white else "black", sf_elo=task["sf_elo"],
        result=outcome.result() if outcome else "*",
        termination=outcome.termination.name if outcome else "max_ply",
        score=score, ply=len(board.move_stack),
        moves=" ".join(m.uci() for m in board.move_stack),
        behavior=behavior,
    )


def run(task):
    final = str(MODELS["final"])
    if task["kind"] == "selfplay":
        return play_clone_game(task, final, final, "final_vs_final")
    if task["kind"] == "vs_active_v2":
        if task["task"] % 2 == 0:
            return play_clone_game(task, final, str(MODELS["active_v2"]), "final_white")
        return play_clone_game(task, str(MODELS["active_v2"]), final, "final_black")
    if task["kind"] == "vs_v1":
        if task["task"] % 2 == 0:
            return play_clone_game(task, final, str(MODELS["v1"]), "final_white")
        return play_clone_game(task, str(MODELS["v1"]), final, "final_black")
    return play_vs_stockfish(task)


def completed_tasks():
    done = set()
    if GAMES.exists():
        for line in GAMES.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["task"])
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    for name, path in MODELS.items():
        if not path.exists():
            raise SystemExit(f"Falta modelo {name}: {path}")
    hashes = {k: digest(p.read_bytes()) for k, p in MODELS.items()}
    if len(set(hashes.values())) != len(hashes):
        raise SystemExit(f"Modelos duplicados, revisar rutas: {hashes}")
    (OUT / "sim").mkdir(parents=True, exist_ok=True)
    meta = OUT / "sim" / "meta.json"
    meta.write_text(json.dumps(dict(models=hashes, specs=specs()), indent=1), encoding="utf-8")
    done = completed_tasks()
    todo = [t for t in specs() if t["task"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"pendientes={len(todo)} hashes={hashes}", flush=True)
    with open(GAMES, "a", encoding="utf-8") as sink, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, t): t["task"] for t in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            record = fut.result()
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            if n % 25 == 0:
                print(f"simuladas {n}/{len(todo)}", flush=True)
    # Resumen por grupo
    records = [json.loads(l) for l in GAMES.read_text(encoding="utf-8").splitlines() if l.strip()]
    summary = {}
    groups = defaultdict(list)
    for r in records:
        groups[(r["kind"], r["label"])].append(r)
    for key, rs in sorted(groups.items()):
        plies = [r["ply"] for r in rs]
        results = Counter(r["result"] for r in rs)
        summary[str(key)] = dict(n=len(rs), mean_ply=float(np.mean(plies)), results=dict(results))
    (OUT / "sim" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
