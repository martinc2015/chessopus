"""Ajuste del muestreo con jugadas humanas y errores observados en calibración."""

import argparse
import io
import json
import sqlite3
import zipfile

import chess.engine
import numpy as np
from scipy.optimize import minimize

from engine.personal import PersonalEngine, position_key
from .archive import atomic_write, digest, write_json
from .importer import ROOT
from .quality import sample


def flatten(groups):
    offsets = np.cumsum([0] + [len(x) for x in groups[:-1]])
    return np.concatenate(groups, axis=0), offsets


def calibrate_model(referee, root=ROOT):
    engine = PersonalEngine(root / "clone.zip")
    ids = json.loads((root / "splits.json").read_text())["calibration"]
    groups, targets, quality, habits = [], [], [], []
    from engine.style_features import candidates, tactical_values
    from engine.personal import sampling_features

    with sqlite3.connect(root / "history.sqlite3") as db:
        # Dos posiciones por partida como máximo, con selección reproducible.
        examples = sample(db, ids, 157, len(ids)) + sample(db, ids, 872, len(ids))
    used = set()
    for ident, ply, board, actual in examples:
        if (ident, ply) in used:
            continue
        used.add((ident, ply))
        if position_key(board.fen()) in engine.policy["positions"]:
            continue
        moves = list(board.legal_moves)
        X = np.asarray(
            candidates(board, moves, board.peek() if board.move_stack else None)
        )
        raw = engine.model.predict(X, prediction_type="RawFormulaVal", thread_count=1)
        info = referee.analyse(
            board, chess.engine.Limit(depth=8), multipv=len(moves), game=ident
        )
        scores = {
            v["pv"][0]: np.clip(
                v["score"].pov(board.turn).score(mate_score=1000), -1000, 1000
            )
            for v in info
        }
        loss = max(scores.values()) - np.array([scores[m] for m in moves])
        features = sampling_features(
            raw, X, engine.policy["temperature"], tactical_values(board, moves)
        )
        groups.append(features)
        targets.append(moves.index(chess.Move.from_uci(actual)))
        quality.append(
            np.column_stack(
                (loss >= 50, loss >= 100, loss >= 200, np.minimum(loss, 500) / 500)
            )
        )
        habits.append(features[:, 1:-1])
    x, offsets = flatten(groups)
    q, _ = flatten(quality)
    h, _ = flatten(habits)
    ix = offsets + np.asarray(targets)
    lengths = [len(g) for g in groups]

    def measurements(weights):
        scores = x @ weights
        weights_exp = np.exp(
            scores - np.repeat(np.maximum.reduceat(scores, offsets), lengths)
        )
        p = weights_exp / np.repeat(np.add.reduceat(weights_exp, offsets), lengths)
        style_gap = (p @ h) / len(groups) - h[ix].mean(axis=0)
        error_gap = (p @ q) / len(groups) - q[ix].mean(axis=0)
        nll = -np.log(p[ix]).mean()
        return nll, style_gap, error_gap

    start = np.zeros(x.shape[1])
    start[0] = 1

    def objective(w):
        nll, style, errors = measurements(w)
        return (
            nll
            + 32 * (errors @ errors)
            + 10 * (style @ style)
            + 0.01 * np.sum((w - start) ** 2)
        )

    opt = minimize(
        objective,
        start,
        method="L-BFGS-B",
        bounds=[(0.6, 4)] + [(-2, 2)] * (len(start) - 2) + [(0.0, 2.0)],
    )
    if not opt.success:
        raise ValueError(opt.message)
    engine.policy["sampling_weights"] = opt.x.tolist()
    with zipfile.ZipFile(root / "clone.zip") as bundle:
        cbm = bundle.read("model.cbm")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("model.cbm", cbm)
        bundle.writestr("policy.json", json.dumps(engine.policy, separators=(",", ":")))
    result = {
        "positions": len(groups),
        "referee": referee.id["name"],
        "depth": 8,
        "weights": opt.x.tolist(),
        "errors_before": measurements(start)[2].tolist(),
        "errors_after": measurements(opt.x)[2].tolist(),
        "human": q[ix].mean(axis=0).tolist(),
        "model_sha256": digest(out.getvalue()),
    }
    atomic_write(root / "clone.zip", out.getvalue())
    write_json(root / "calibration.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable")
    args = parser.parse_args()
    with chess.engine.SimpleEngine.popen_uci(args.executable) as referee:
        referee.configure({"Threads": 1, "Hash": 32})
        calibrate_model(referee)
