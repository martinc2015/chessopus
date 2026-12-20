"""Ajuste en partidas humanas y evaluación pareada por partida completa."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import io
import json
import re
import sqlite3

import chess.pgn
import numpy as np

from engine.personal import PersonalEngine
from engine.style_features import phase
from history.archive import digest, fetch
from history.dataset import decisions
from history.importer import USER
from history.stage3.data import windows
from . import DATA
from .policy import FIT_PER_GAME, fit, residual_design, tilt

METRICS = ("mean_p", "top1", "top3", "log_loss")
MIN_HOLDOUT = 60


def corpus():
    with closing(sqlite3.connect((DATA / "history.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        all_ids = db.execute("SELECT id,url,end_time FROM games ORDER BY end_time,id").fetchall()
        ledger = db.execute("""SELECT g.id,g.end_time FROM games g JOIN moves m
            ON g.id=m.game_id AND m.own=1 WHERE g.result!='unfinished'
            GROUP BY g.id ORDER BY g.end_time,g.id""").fetchall()
    return all_ids, ledger, list(windows(ledger))


def games_in(rows):
    with closing(sqlite3.connect((DATA / "history.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        return [(date, list(decisions(db, ident))) for ident, date in rows]


def init_eval(base, weights):
    global engine, residual
    engine = PersonalEngine(base)
    residual = None if weights is None else np.asarray(weights)


def observations(records):
    for fen, uci, prev in records:
        board = chess.Board(fen)
        previous = chess.Move.from_uci(prev) if prev else None
        trace = {}
        moves, p, book = engine.probabilities(board, previous=previous, trace=trace)
        design = residual_design(board, moves, p, book, trace, previous)
        yield board, moves, moves.index(chess.Move.from_uci(uci)), p, design


def fit_game(records):
    relevant = [r for r in records if phase(chess.Board(r[0]))]
    offsets = np.linspace(0, len(relevant)-1, min(FIT_PER_GAME, len(relevant)), dtype=int)
    examples = []
    for _, _, chosen, p, design in observations([relevant[i] for i in offsets]):
        if design is not None:
            idx, features = design
            if chosen in idx:
                examples.append((features, np.asarray(p)[idx], int(np.searchsorted(idx, chosen))))
    return examples


def train(base, games, workers):
    if not games:
        raise ValueError("Sin partidas para estimar residuos")
    last = games[-1][0]
    with ProcessPoolExecutor(workers, initializer=init_eval, initargs=(base, None)) as pool:
        examples = list(pool.map(fit_game, (records for _, records in games), chunksize=2))
    return fit(examples, [(last-date)/86400 for date, _ in games])


def scores(p, chosen):
    ordered = np.argsort(-np.asarray(p), kind="stable")
    return np.array((p[chosen], ordered[0] == chosen, chosen in ordered[:3],
                     -np.log(max(1e-12, p[chosen]))))


def score_game(records):
    groups = defaultdict(lambda: [np.zeros(4), np.zeros(4), 0])
    habits = defaultdict(lambda: np.zeros(4))
    for board, moves, chosen, p, design in observations(records):
        q = tilt(p, design, residual)
        game_phase = phase(board)
        before, after = scores(p, chosen), scores(q, chosen)
        for key in ("all", str(game_phase)):
            item = groups[key]
            item[0] += before
            item[1] += after
            item[2] += 1
        captures = np.array([board.is_capture(move) for move in moves])
        checks = np.array([board.gives_check(move) for move in moves])
        for label, mask in (("capture", captures), ("check", checks)):
            if mask.any():
                habits[f"{game_phase}/{label}"] += (1, mask[chosen], np.asarray(p)[mask].sum(), q[mask].sum())
    return dict(groups), dict(habits)


def evaluate(base, weights, games, workers):
    with ProcessPoolExecutor(workers, initializer=init_eval, initargs=(base, weights)) as pool:
        return list(pool.map(score_game, (r for _, r in games), chunksize=2))


def summarize(records):
    result = {}
    rng = np.random.default_rng(514151)
    for key in ("all", "0", "1", "2"):
        items = [g[key] for g, _ in records if key in g]
        if not items:
            continue
        a, b, n = (np.array([item[i] for item in items]) for i in range(3))
        a, b = a/n[:, None], b/n[:, None]
        delta = b - a
        draws = rng.integers(len(items), size=(4000, len(items)))
        ci = np.quantile(delta[draws].mean(axis=1), [.025, .975], axis=0)
        result[key] = dict(games=len(items), decisions=int(n.sum()), metrics={
            name: dict(base=float(a[:, i].mean()), candidate=float(b[:, i].mean()),
                       delta=float(delta[:, i].mean()), ci95=ci[:, i].tolist())
            for i, name in enumerate(METRICS)})
    habits = defaultdict(lambda: np.zeros(4))
    for _, game in records:
        for key, values in game.items():
            habits[key] += values
    result["behavior"] = {key: dict(n=int(v[0]), actual=v[1]/v[0], base=v[2]/v[0], candidate=v[3]/v[0])
                          for key, v in habits.items() if v[0]}
    return result


def gate(report):
    metrics = report["all"]["metrics"]
    p = metrics["mean_p"]
    return bool(p["delta"] >= .005 and p["ci95"][0] > 0
        and metrics["log_loss"]["delta"] <= 0 and metrics["top1"]["delta"] >= -.01
        and all(b["metrics"]["mean_p"]["delta"] >= -.01 for key, b in report.items()
                if key in ("0", "1", "2") and b["decisions"] >= 200)
        and all(abs(b["candidate"]-b["actual"]) <= abs(b["base"]-b["actual"]) + .05
                for b in report["behavior"].values() if b["n"] >= 200))


def game_key(url):
    return url.rstrip("/").rsplit("/", 1)[-1]


def eligible_holdout(entries, known, cutoff):
    accepted = {}
    for item in entries:
        end = item["end_time"]
        key = game_key(item["url"])
        if item["rules"] != "chess" or end <= cutoff or key in known or key in accepted:
            continue
        colors = [c for c in ("white", "black") if item[c]["username"].casefold() == USER]
        if len(colors) != 1 or not item.get("pgn"):
            continue
        game = chess.pgn.read_game(io.StringIO(item["pgn"]))
        if game is None or game.errors or game.headers.get("Result") not in ("1-0","0-1","1/2-1/2"):
            continue
        board = game.board()
        if type(board) is not chess.Board or board.chess960:
            continue
        records, previous = [], None
        for move in game.mainline_moves():
            if board.turn == (colors[0] == "white"):
                records.append((board.fen(), move.uci(), previous))
            board.push(move)
            previous = move.uci()
        if records:
            accepted[key] = dict(id=key, url=item["url"], end_time=end, pgn_sha256=digest(item["pgn"].encode()),
                                 records=records)
    return sorted(accepted.values(), key=lambda g: (g["end_time"], g["id"]))


def fetch_holdout(cutoff, known):
    from datetime import datetime, timezone
    base = f"https://api.chess.com/pub/player/{USER}/games/"
    headers = {"User-Agent": f"ChessOpus/1.0 (Chess.com player: {USER})"}
    raw, _ = fetch(base+"archives", headers)
    first = datetime.fromtimestamp(cutoff, timezone.utc).strftime("%Y/%m")
    entries = []
    pattern = re.compile(re.escape(base) + r"\d{4}/(0[1-9]|1[0-2])")
    for url in sorted(set(json.loads(raw)["archives"])):
        if pattern.fullmatch(url) is None:
            raise ValueError("Archivo mensual inesperado")
        if url[len(base):] >= first:
            data, _ = fetch(url, headers)
            entries.extend(json.loads(data)["games"])
    return eligible_holdout(entries, known, cutoff)
