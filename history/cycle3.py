"""Ciclo 3: rasgos de estilo adicionales y CatBoost reentrenado.

Agrega al final de FEATURES (compatible: los indices viejos no cambian):
pareja de alfiles, torre en columna abierta, jaque descubierto, peon central
defendido, pieza clavada movilizada, captura al paso, perdida de derechos de
enroque, escudo de peones del rey rival y ataques en mitad rival. Reentrena
con ponderacion temporal, reajusta las capas en calibration y evalua en
validation. Solo se promueve si supera al ciclo 2 sin regresiones por fase.
"""

import copy
import io
import json
import pickle
import sqlite3
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize

from engine.personal import PersonalEngine, sampling_features
from engine.probe import risk_features
from engine.style_features import FEATURES, candidates
from . import cycles as C
from .archive import atomic_write, digest, write_json
from .cycle2 import build_candidate, fit_risk, fit_sampling, game_weights
from .dataset import load_group, prepare
from .importer import ROOT


def recompute_rows(task):
    ident, group = task
    src = C.CACHE / group / (ident + ".pkl")
    dst = C.CACHE / (group + "_v2") / (ident + ".pkl")
    if dst.exists():
        return dst
    records = pickle.loads(src.read_bytes())
    for rec in records:
        board = chess.Board(rec["fen"])
        moves = list(board.legal_moves)
        previous = chess.Move.from_uci(rec["prev"]) if rec["prev"] else None
        rec["rows"] = np.asarray(candidates(board, moves, previous), dtype=np.int16)
    atomic_write(dst, pickle.dumps(records))
    return dst


def load_v2(group, ids):
    (C.CACHE / (group + "_v2")).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        list(pool.map(recompute_rows, [(i, group) for i in ids]))
    return [
        pickle.loads((C.CACHE / (group + "_v2") / (i + ".pkl")).read_bytes())
        for i in ids
    ]


def main():
    cal = load_v2("calibration", C.RECENT_SPLITS["calibration"])
    val = load_v2("validation", C.RECENT_SPLITS["validation"])
    foldc = load_v2("foldc", C.fold_c())
    width = val[0][0]["rows"].shape[1]
    assert width == len(FEATURES), (width, len(FEATURES))
    with tempfile.TemporaryDirectory(prefix="chessopus-c3-") as tmp:
        groups = prepare(ROOT, {"train": C.RECENT_SPLITS["train"]}, Path(tmp))
        X, chosen, sizes = load_group(groups["train"])
    gw = game_weights(C.RECENT_SPLITS["train"])
    assert len(gw) == len(sizes)
    y = np.zeros(len(X), dtype=np.uint8)
    y[np.cumsum(sizes) - sizes + chosen] = 1
    model = CatBoostClassifier(
        iterations=450, depth=8, learning_rate=0.13, random_seed=42,
        thread_count=12, verbose=100, allow_writing_files=False,
    )
    model.fit(X, y, sample_weight=np.repeat(gw, sizes))
    del X, y
    from .cycle2 import calibrate_temperature

    temp, _ = calibrate_temperature(model, cal)
    sampling_w, n_sampling = fit_sampling(model, cal, temp)
    risk_w, n_risk = fit_risk(model, cal, temp, sampling_w)
    policy = {
        "schema": 1, "features": FEATURES, "user": "nk_martin",
        "temperature": temp, "positions": C.PREFS["positions"],
        "recent_book": C.PREFS["recent_book"], "habits": C.PREFS["habits"],
        "sampling_weights": sampling_w, "risk_weights": risk_w,
        "probe": {"engine": "Stockfish 19", "depth": 5},
    }
    engine3 = SimpleNamespace(model=model, policy=policy)
    habit_w, habit_fun, habit_n = C.fit_habits(cal, engine3, C.PREFS["habits"], extended=True)
    policy["habit_weights"] = habit_w
    out = dict(
        temperature=temp, sampling_n=n_sampling, risk_n=n_risk, habit_n=habit_n,
        features_added=FEATURES[-10:],
        feature_importance=dict(zip(FEATURES, model.feature_importances_.tolist())),
        cycle3_val=C.evaluate(val, C.stack_probs(val, engine3, C.PREFS["habits"], habit_w, extended=True)),
    )
    cycle2 = json.loads((C.OUT / "cycle2.json").read_bytes())
    out["cycle2_val"] = cycle2["cycle2_val"]
    payload = build_candidate(model, policy)
    atomic_write(C.OUT / "cycle3-candidate.zip", payload)
    out["candidate_sha256"] = digest(payload)
    write_json(C.OUT / "cycle3.json", out)
    print("cycle3 all", out["cycle3_val"]["all"], flush=True)
    print("cycle3 unseen", out["cycle3_val"].get("unseen"), flush=True)
    C.checkpoint("cycle3-done", dict(sha256=out["candidate_sha256"], all=out["cycle3_val"]["all"]))


if __name__ == "__main__":
    main()
