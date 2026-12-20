"""Ciclos de auditoria/mejora v3: extraccion cacheada y evaluacion por capas.

Los registros guardan, por decision humana, la posicion (fen/jugada previa),
los rasgos de cada alternativa legal, la perdida Stockfish (profundidad 5,
multipv) y el valor tactico local. Con eso se pueden reevaluar pilas de
modelos (CatBoost + muestreo + riesgo + habitos + repertorio) sin repetir
busquedas caras, ajustando cada capa solo con datos de calibracion.
"""

import argparse
import io
import json
import pickle
import sqlite3
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
from scipy.optimize import minimize

from engine.habits import design, flags, motifs
from engine.personal import PersonalEngine, position_key, sampling_features
from engine.probe import losses, risk_features
from engine.style_features import candidates, phase, tactical_values
from .archive import atomic_write, digest, write_json
from .dataset import decisions
from .importer import ROOT

OUT = ROOT / "style-v3"
CACHE = OUT / "cache"
BASE = ROOT / "style-v2"
RECENT_SPLITS = json.loads((BASE / "recent" / "splits.json").read_bytes())
PREFS = json.loads((BASE / "recent" / "preferences.json").read_bytes())
OLD = BASE / "previous.zip"
ACTIVE = BASE / "active.zip"


def fold_c():
    """Partidas de los ultimos 130 juegos ya usadas como auditoria previa.

    No entraron en train/calibration/validation de style-v2/recent: sirven
    como confirmacion final intocada por los ajustes de los ciclos.
    """
    audit = set(json.loads((BASE / "comparison.json").read_bytes())["games"])
    used = set()
    for ids in RECENT_SPLITS.values():
        used.update(ids)
    eligible = [
        r[0]
        for r in sqlite3.connect(ROOT / "history.sqlite3").execute(
            "SELECT id FROM games WHERE result!='unfinished' "
            "AND EXISTS (SELECT 1 FROM moves WHERE game_id=games.id AND own=1) "
            "ORDER BY end_time,id"
        )
    ]
    return [i for i in eligible[-130:] if i in audit and i not in used]


def _extract_game(task):
    ident, group = task
    path = CACHE / group / (ident + ".pkl")
    if path.exists():
        return path
    from engine.probe import losses as measure

    records = []
    with sqlite3.connect(ROOT / "history.sqlite3") as db:
        rows = list(decisions(db, ident))
    for fen, actual, prev in rows:
        board = chess.Board(fen)
        moves = list(board.legal_moves)
        previous = chess.Move.from_uci(prev) if prev else None
        records.append(
            dict(
                game=ident,
                fen=fen,
                prev=prev,
                actual=actual,
                chosen=[m.uci() for m in moves].index(actual),
                rows=np.asarray(
                    candidates(board, moves, previous), dtype=np.int16
                ),
                loss=np.asarray(measure(board, moves), dtype=np.float32),
                tactical=np.asarray(
                    tactical_values(board, moves), dtype=np.float32
                ),
                phase=phase(board),
                fullmove=board.fullmove_number,
                white=int(board.turn),
            )
        )
    atomic_write(path, pickle.dumps(records))
    return path


def extract(groups, workers=12):
    CACHE.mkdir(parents=True, exist_ok=True)
    tasks = []
    for group, ids in groups.items():
        (CACHE / group).mkdir(parents=True, exist_ok=True)
        tasks += [(i, group) for i in ids]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(_extract_game, tasks), 1):
            if n % 20 == 0:
                print(f"extraccion {n}/{len(tasks)}", flush=True)


def load(group, ids):
    return [
        pickle.loads((CACHE / group / (i + ".pkl")).read_bytes()) for i in ids
    ]


def record_board(rec):
    return chess.Board(rec["fen"])


def catboost_raw(model, rows):
    return model.predict(
        rows, prediction_type="RawFormulaVal", thread_count=1
    ).astype(float)


def base_scores(rec, raw, policy):
    """Pila muestreo -> riesgo, igual que PersonalEngine (sin habitos)."""
    rows = rec["rows"]
    scores = np.asarray(raw, dtype=float)
    if "sampling_weights" in policy:
        signals = sampling_features(
            scores, rows, policy["temperature"], rec["tactical"]
        )
        scores = signals @ np.asarray(policy["sampling_weights"])
    if "risk_weights" in policy:
        feats = np.column_stack(
            (scores - scores.max(), risk_features(rec["loss"], rows))
        )
        scores = feats @ np.asarray(policy["risk_weights"])
    return scores


def extended_design(base, raw, rec, policy_habits):
    from engine.habits import design_extended

    board = record_board(rec)
    moves = list(board.legal_moves)
    return design_extended(
        base, raw, rec["loss"], rec["rows"], board, moves, policy_habits
    )


def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()


def book_counts(rec, positions=None):
    counts = (positions or PREFS["positions"]).get(position_key(rec["fen"]), {})
    return counts


def probs_for(rec, model_p, book_alpha=0.0, singleton_beta=1.0, phase_scale=1.0):
    moves = list(record_board(rec).legal_moves)
    uci = [m.uci() for m in moves]
    counts = book_counts(rec)
    total = sum(counts.values())
    if total >= 2:
        emp = np.array(
            [PREFS["recent_book"][position_key(rec["fen"])].get(m, 0.0) for m in uci]
        )
        emp = emp / emp.sum()
        if book_alpha:
            w = emp * total
            return (w + book_alpha * model_p) / (total + book_alpha), "book"
        return emp, "book"
    p = model_p
    if total == 1:
        emp = np.array([counts.get(m, 0) for m in uci], dtype=float)
        p = (p + singleton_beta * emp) / (1 + singleton_beta)
        return p, "singleton"
    return p, "unseen"


def evaluate(records_games, probs_games):
    buckets = defaultdict(list)
    for game, probs in zip(records_games, probs_games):
        for rec, (p, kind) in zip(game, probs):
            a = rec["chosen"]
            rank = int((p > p[a]).sum()) + 1
            obs = [float(p[a]), float(rank == 1), float(rank <= 3)]
            loss = rec["loss"]
            phase_name = ("opening", "middle", "ending")[rec["phase"]]
            labels = ["all", kind, phase_name, "white" if rec["white"] else "black"]
            if rec["phase"] == 1 or True:
                labels.append(f"{kind}_{phase_name}")
            if int((loss <= 50).sum()) >= 2 and len(p) > 1:
                labels.append("choice")
            if loss[a] >= 200:
                labels.append("human_blunder≥200")
            for label in labels:
                buckets[label].append(obs)
    return {
        k: dict(n=len(v), mean_p=float(np.mean([x[0] for x in v])),
                top1=float(np.mean([x[1] for x in v])),
                top3=float(np.mean([x[2] for x in v])))
        for k, v in sorted(buckets.items())
    }


def stack_probs(games, engine, habits_policy=None, habit_w=None,
                extended=False, book_alpha=0.0, singleton_beta=1.0,
                phase_scales=(1.0, 1.0, 1.0)):
    """Probabilidades de la pila completa para registros cacheados."""
    policy = engine.policy
    out = []
    for game in games:
        probs = []
        for rec in game:
            board = record_board(rec)
            moves = list(board.legal_moves)
            raw = catboost_raw(engine.model, rec["rows"])
            base = base_scores(rec, raw, policy)
            if habit_w is not None:
                if extended:
                    X = extended_design(base, raw, rec, habits_policy)
                else:
                    X = design(base, raw, rec["loss"], rec["rows"], board,
                               moves, habits_policy)
                logits = X @ np.asarray(habit_w)
                model_p = softmax(logits * phase_scales[rec["phase"]])
            else:
                model_p = softmax(base - base.max()) if "risk_weights" in policy or "sampling_weights" in policy else None
                if model_p is None:
                    from engine.personal import distribution
                    model_p = distribution(base, [m.uci() for m in moves], {}, policy["temperature"])
            probs.append(probs_for(rec, model_p, book_alpha, singleton_beta))
        out.append(probs)
    return out


def fit_habits(games, engine, habits_policy, extended=False, dims=None):
    """Ajusta la capa de habitos sobre calibracion (choice/only_good)."""
    policy = engine.policy
    recs, Xs, sizes, chosen, losses = [], [], [], [], []
    for game in games:
        for rec in game:
            counts = book_counts(rec)
            if sum(counts.values()) >= 2 or len(rec["rows"]) < 2:
                continue
            if sum(counts.values()) == 1:
                continue
            board = record_board(rec)
            moves = list(board.legal_moves)
            raw = catboost_raw(engine.model, rec["rows"])
            base = base_scores(rec, raw, policy)
            if extended:
                X = extended_design(base, raw, rec, habits_policy)
            else:
                X = design(base, raw, rec["loss"], rec["rows"], board,
                           moves, habits_policy)
            recs.append(rec)
            Xs.append(X)
            sizes.append(len(X))
            chosen.append(rec["chosen"])
            losses.append(rec["loss"])
    X = np.concatenate(Xs).astype(float)
    sizes = np.array(sizes)
    ix = np.r_[0, sizes.cumsum()[:-1]]
    chosen_idx = ix + np.array(chosen)
    loss_all = np.concatenate(losses)
    style = np.column_stack(
        (loss_all >= 100, loss_all >= 200, np.minimum(loss_all, 500) / 500, X[:, 6:])
    )
    prior = np.zeros(X.shape[1])
    prior[0] = 1.0
    ndim = X.shape[1] if dims is None else dims

    def objective(w):
        logits = X @ w
        mx = np.maximum.reduceat(logits, ix)
        e = np.exp(logits - np.repeat(mx, sizes))
        p = e / np.repeat(np.add.reduceat(e, ix), sizes)
        gap = (p @ style) / len(sizes) - style[chosen_idx].mean(axis=0)
        return (
            -np.log(np.maximum(p[chosen_idx], 1e-50)).mean()
            - 4 * p[chosen_idx].mean()
            + 30 * float(gap @ gap)
            + 0.012 * float(((w - prior) ** 2).sum())
        )

    bounds = [(0.5, 2.8), (0.05, 2.0)] + [
        (-2, 2) if j < ndim else (0, 0) for j in range(2, X.shape[1])
    ]
    opt = minimize(objective, prior, method="L-BFGS-B", bounds=bounds)
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.tolist(), float(opt.fun), len(sizes)


def old_structure_probs(games, engine_old):
    """Reproduce previous.zip: repertorio viejo o muestreo+riesgo."""
    from engine.personal import distribution

    out = []
    for game in games:
        probs = []
        for rec in game:
            board = record_board(rec)
            moves = list(board.legal_moves)
            uci = [m.uci() for m in moves]
            counts_old = engine_old.policy["positions"].get(
                position_key(rec["fen"]), {}
            )
            if sum(counts_old.values()) >= 2:
                emp = np.array([counts_old.get(m, 0) for m in uci], dtype=float)
                probs.append((emp / emp.sum(), "book"))
                continue
            raw = catboost_raw(engine_old.model, rec["rows"])
            base = base_scores(rec, raw, engine_old.policy)
            p = distribution(base, uci, counts_old, 1.0)
            kind = "singleton" if sum(counts_old.values()) == 1 else "unseen"
            probs.append((p, kind))
        out.append(probs)
    return out


def checkpoint(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / f"checkpoint-{name}.json", payload)
    print("checkpoint", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract", "baseline", "foldc"])
    args = parser.parse_args()
    groups = {
        "calibration": RECENT_SPLITS["calibration"],
        "validation": RECENT_SPLITS["validation"],
        "foldc": fold_c(),
    }
    if args.command == "extract":
        print({k: len(v) for k, v in groups.items()}, flush=True)
        extract(groups)
        checkpoint("extract-done", {k: len(v) for k, v in groups.items()})
        return
    val = load("validation", groups["validation"])
    cal = load("calibration", groups["calibration"])
    old_engine = PersonalEngine(OLD)
    active_engine = PersonalEngine(ACTIVE)
    result = {}
    result["previous"] = evaluate(val, old_structure_probs(val, old_engine))
    result["active"] = evaluate(
        val,
        stack_probs(
            val,
            active_engine,
            habits_policy=active_engine.policy["habits"],
            habit_w=active_engine.policy["habit_weights"],
        ),
    )
    # Stockfish solo (profundidad 5): top1 / masa sobre la mejor jugada.
    buckets = defaultdict(list)
    for game in val:
        for rec in game:
            loss = rec["loss"]
            best = loss == loss.min()
            buckets["all"].append([float(best[rec["chosen"]]),
                                    float(best[rec["chosen"]] / best.sum()),
                                    float(loss[rec["chosen"]])])
    result["stockfish_d5"] = {
        k: dict(n=len(v), top1=float(np.mean([x[0] for x in v])),
                mean_loss_cp=float(np.mean([x[2] for x in v])))
        for k, v in buckets.items()
    }
    result["sha256"] = dict(
        previous=digest(OLD.read_bytes()), active=digest(ACTIVE.read_bytes())
    )
    result["foldc_games"] = len(groups["foldc"])
    write_json(OUT / "baseline.json", result)
    print(json.dumps(result["active"], indent=1)[:2000], flush=True)


if __name__ == "__main__":
    main()
