"""Auditoría independiente de pérdidas en centipeones con Stockfish UCI."""

import argparse
import json
import random
import sqlite3
from statistics import mean

import chess
import chess.engine
import numpy as np

from engine.personal import PersonalEngine
from .archive import digest, write_json
from .importer import ROOT


def sample(db, ids, seed, size):
    rng = random.Random(seed)
    ids = ids.copy()
    rng.shuffle(ids)
    examples = []
    for ident in ids:
        (start,) = db.execute(
            "SELECT initial_fen FROM games WHERE id=?", (ident,)
        ).fetchone()
        board = chess.Board(start)
        choices = []
        for ply, own, uci in db.execute(
            "SELECT ply,own,uci FROM moves WHERE game_id=? ORDER BY ply", (ident,)
        ):
            if own and board.fullmove_number >= 6 and board.legal_moves.count() > 1:
                choices.append((ply, board.copy(stack=1), uci))
            board.push_uci(uci)
        if choices:
            examples.append((ident, *rng.choice(choices)))
        if len(examples) == size:
            break
    return examples


def compare(db, ids, clone, referee, size, depth, seed):
    rng = random.Random(seed)
    examples = []
    for ident, ply, board, actual in sample(db, ids, seed, size):
        moves, prob, _ = clone.probabilities(board)
        played = rng.choices(moves, weights=prob, k=1)[0].uci()
        # Todas las alternativas se evalúan con la misma profundidad en una sola búsqueda.
        info = referee.analyse(
            board, chess.engine.Limit(depth=depth), multipv=len(moves), game=ident
        )
        scores = {
            item["pv"][0].uci(): max(
                -1000, min(1000, item["score"].pov(board.turn).score(mate_score=1000))
            )
            for item in info
        }
        if set(scores) != {m.uci() for m in moves}:
            raise ValueError("Evaluación incompleta de las alternativas")
        best = max(scores.values())
        losses = np.array([best - scores[m.uci()] for m in moves])
        examples.append(
            {
                "game": ident,
                "ply": ply,
                "actual": actual,
                "sampled": played,
                "human_loss": best - scores[actual],
                "sampled_loss": best - scores[played],
                "expected_loss": float(prob @ losses),
                "clone_inaccuracy": float(prob @ (losses >= 50)),
                "clone_mistake": float(prob @ (losses >= 100)),
                "clone_blunder": float(prob @ (losses >= 200)),
            }
        )
    summary = {}
    for name, threshold in (("inaccuracy", 50), ("mistake", 100), ("blunder", 200)):
        human = [x["human_loss"] >= threshold for x in examples]
        clone_rates = [x["clone_" + name] for x in examples]
        gaps = np.asarray(clone_rates) - np.asarray(human)
        bootstrap = (
            np.random.default_rng(seed)
            .choice(gaps, size=(2000, len(examples)))
            .mean(axis=1)
        )
        summary[name] = {
            "human": mean(human),
            "clone": mean(clone_rates),
            "gap_ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        }
    summary["mean_cp"] = {
        "human": mean(x["human_loss"] for x in examples),
        "clone": mean(x["expected_loss"] for x in examples),
    }
    return {"n": len(examples), "summary": summary, "examples": examples}


def evaluate_quality(root, executable, size=180, depth=8):
    clone = PersonalEngine(root / "clone.zip")
    ids = json.loads((root / "splits.json").read_text())["validation"]
    with (
        sqlite3.connect(root / "history.sqlite3") as db,
        chess.engine.SimpleEngine.popen_uci(executable) as referee,
    ):
        referee.configure({"Threads": 1, "Hash": 32})
        report = compare(db, ids, clone, referee, size, depth, 401)
        used = {e["game"] for e in report["examples"]}
        remaining = [ident for ident in ids if ident not in used]
        if remaining:
            report["replication"] = compare(
                db, remaining, clone, referee, len(remaining), depth, 710
            )
        report.update(
            {
                "referee": referee.id["name"],
                "depth": depth,
                "seed": 401,
                "model_sha256": digest((root / "clone.zip").read_bytes()),
            }
        )
        write_json(root / "quality.json", report)
        print(report["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", help="Ruta al ejecutable UCI de Stockfish")
    parser.add_argument("--size", type=int, default=180)
    parser.add_argument("--depth", type=int, default=8)
    args = parser.parse_args()
    evaluate_quality(ROOT, args.executable, args.size, args.depth)
