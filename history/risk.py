"""Aprende cuánto pesan la precisión y los errores en decisiones personales comparables."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import io
import json
import os
import random
import sqlite3
import zipfile

import chess
import numpy as np
from scipy.optimize import minimize

from engine.personal import PersonalEngine, position_key, sampling_features
from engine.probe import losses, risk_features
from engine.style_features import candidates, tactical_values
from .archive import atomic_write, digest, write_json
from .calibration import flatten
from .dataset import decisions
from .importer import ROOT


@lru_cache(maxsize=1)
def base_model(root):
    return PersonalEngine(root / "clone.zip")


def examples(task):
    root, ident = task
    clone = base_model(root)
    with sqlite3.connect(root / "history.sqlite3") as db:
        rows = [
            row
            for row in decisions(db, ident)
            if position_key(row[0]) not in clone.policy["positions"]
        ]
    rng = random.Random(ident)
    examples = []
    for fen, actual, previous in rng.sample(rows, min(14, len(rows))):
        board = chess.Board(fen)
        moves = list(board.legal_moves)
        if len(moves) < 2:
            continue
        X = np.asarray(
            candidates(
                board, moves, chess.Move.from_uci(previous) if previous else None
            )
        )
        raw = clone.model.predict(X, prediction_type="RawFormulaVal", thread_count=1)
        base = (
            sampling_features(
                raw, X, clone.policy["temperature"], tactical_values(board, moves)
            )
            @ clone.policy["sampling_weights"]
        )
        loss = losses(board, moves)
        feats = np.column_stack((base - base.max(), risk_features(loss, X)))
        examples.append((feats, moves.index(chess.Move.from_uci(actual)), loss))
    return examples


def main(root=ROOT):
    ids = json.loads((root / "splits.json").read_text())["calibration"]
    records = []
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        for group in pool.map(examples, ((root, ident) for ident in ids)):
            records.extend(group)
    x, offsets = flatten([r[0] for r in records])
    lengths = [len(r[0]) for r in records]
    labels = offsets + np.asarray([r[1] for r in records])
    start = np.zeros(x.shape[1])
    start[0] = 1.0

    def objective(w):
        score = x @ w
        score -= np.repeat(np.maximum.reduceat(score, offsets), lengths)
        mass = np.exp(score)
        p = mass / np.repeat(np.add.reduceat(mass, offsets), lengths)
        penalty = 0.002 * np.sum((w - start) ** 2)
        gradient = (p @ x) / len(records) - x[labels].mean(axis=0) + 0.004 * (w - start)
        return -np.log(p[labels]).mean() + penalty, gradient

    fit = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.55, 1.6)] + [(-2.0, 2.0)] * (len(start) - 1),
    )
    if not fit.success:
        raise ValueError(fit.message)
    with zipfile.ZipFile(root / "clone.zip") as bundle:
        policy = json.loads(bundle.read("policy.json"))
        model = bundle.read("model.cbm")
    policy["risk_weights"] = fit.x.tolist()
    policy["probe"] = {"engine": "Stockfish 19", "depth": 5}
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("model.cbm", model)
        bundle.writestr("policy.json", json.dumps(policy, separators=(",", ":")))
    atomic_write(root / "clone.zip", data.getvalue())
    report = {
        "calibration_positions": len(records),
        "nll_before": objective(start)[0],
        "regularized_nll_after": float(fit.fun),
        "weights": fit.x.tolist(),
        "sha256": digest(data.getvalue()),
    }
    write_json(root / "risk.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
