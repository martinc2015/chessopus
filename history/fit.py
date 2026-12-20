"""Ajuste y evaluación por decisión entre todas las alternativas legales."""

from collections import Counter, defaultdict
import io
import json
import tempfile
from pathlib import Path
import zipfile

import chess
import numpy as np
from catboost import CatBoostClassifier

from engine.personal import distribution, position_key
from engine.style_features import FEATURES
from .archive import atomic_write, digest, write_json
from .dataset import decisions, load_group


def repertoire(db, ids):
    book = defaultdict(Counter)
    for ident in ids:
        for fen, move, _ in decisions(db, ident):
            book[position_key(fen)][move] += 1
    return book


def alternatives(db, ids, book):
    groups = []
    for ident in ids:
        for fen, move, _ in decisions(db, ident):
            key = position_key(fen)
            uci = [m.uci() for m in chess.Board(fen).legal_moves]
            groups.append((ident, key, uci, book.get(key, {})))
    return groups


def calibrate(raw, groups, sizes, chosen):
    # Solo ejemplos sin repertorio fiable: allí la temperatura afecta el muestreo.
    losses = {}
    for temp in (0.55, 0.7, 0.85, 1.0, 1.15, 1.3):
        offset = 0
        terms = []
        for (_, _, moves, counts), n, actual in zip(groups, sizes, chosen):
            if sum(counts.values()) < 2:
                p = distribution(raw[offset : offset + n], moves, counts, temp)
                terms.append(-np.log(p[actual]))
            offset += n
        losses[temp] = float(np.mean(terms))
    return min(losses, key=losses.get), losses


def audit(raw, X, groups, sizes, chosen, temperature, losses=None):
    buckets = defaultdict(list)
    seen_distribution = defaultdict(Counter)
    counts_by_key = {}
    behaviors = defaultdict(lambda: [0.0, 0.0, 0])
    by_game = defaultdict(lambda: np.zeros(3))
    probe_stats = defaultdict(list)
    offset = 0
    names = [
        "top1",
        "top3",
        "sample_match",
        "uniform",
        "tactical_top1",
        "brier",
        "zero_support",
    ]
    idx = FEATURES.index
    for (ident, key, moves, counts), n, actual in zip(groups, sizes, chosen):
        rows = X[offset : offset + n]
        p = distribution(raw[offset : offset + n], moves, counts, temperature)
        offset += n
        ranking = sorted(
            (i for i in range(n) if p[i] > 0), key=lambda i: (-p[i], moves[i])
        )
        # Referencia fija: prioriza ganancia de material, evitar amenazas y dar jaque.
        tactical = (
            rows[:, idx("exchange")] * 4
            - rows[:, idx("enemy_capture_gain")] * 5
            + rows[:, idx("check")]
            + 100 * rows[:, idx("mate")]
        )
        best = tactical == tactical.max()
        obs = [
            float(ranking[0] == actual),
            float(actual in ranking[:3]),
            float(p[actual]),
            1 / n,
            float(best[actual] / best.sum()),
            float(1 - 2 * p[actual] + p @ p),
            float(p[actual] == 0),
        ]
        frequency = sum(counts.values())
        origin = (
            "unseen"
            if frequency == 0
            else ("singleton" if frequency == 1 else "repertoire")
        )
        phase = ["opening", "middle", "ending"][rows[0, idx("phase")]]
        color = "white" if rows[0, 0] else "black"
        for bucket in ("all", origin, phase, color, "choice" if n > 1 else "forced"):
            buckets[bucket].append(obs)
        by_game[ident] += [1.0, obs[0], obs[2]]
        if losses is not None:
            regret = losses[offset - n : offset]
            best = regret == 0
            err = regret >= 200
            for label in ("all", phase, color):
                probe_stats[label].append(
                    [
                        float(err[actual]),
                        float(p @ err),
                        float(best[actual] / best.sum()),
                        float(p @ best),
                    ]
                )
            if regret[actual] >= 100:
                buckets["actual_loss_100cp"].append(obs)
        if frequency >= 2:
            seen_distribution[key][moves[actual]] += 1
            counts_by_key[key] = counts
        for label, flags in {
            "capture": rows[:, idx("victim")] > 0,
            "check": rows[:, idx("check")],
            "development": rows[:, idx("development")],
            "castle": rows[:, idx("castle")],
            "recapture": rows[:, idx("recapture")],
            "material_offer": rows[:, idx("material_offer")],
            "pawn": rows[:, idx("piece")] == 1,
            "king_in_ending": rows[:, idx("piece")] == 6,
            "attack_king_zone": rows[:, idx("attacks_king")] > 0,
            "passed_pawn": rows[:, idx("passed_pawn")],
            "doubled_pawn": rows[:, idx("doubled_pawn")],
            "equal_capture": (rows[:, idx("victim")] > 0)
            & (
                np.take([0, 1, 3, 3, 5, 9, 20], rows[:, idx("victim")])
                == np.take([0, 1, 3, 3, 5, 9, 20], rows[:, idx("piece")])
            ),
        }.items():
            if label == "king_in_ending" and phase != "ending":
                continue
            behaviors[label][0] += float(flags[actual])
            behaviors[label][1] += float(p @ flags)
            behaviors[label][2] += 1
    metrics = {
        k: {"n": len(v), **dict(zip(names, np.mean(v, axis=0).tolist()))}
        for k, v in buckets.items()
    }
    gaps = []
    for key, observations in seen_distribution.items():
        total = observations.total()
        if total >= 10:
            train = counts_by_key[key]
            train_total = sum(train.values())
            tv = (
                sum(
                    abs(observations[m] / total - train.get(m, 0) / train_total)
                    for m in observations.keys() | train.keys()
                )
                / 2
            )
            gaps.append((total, tv))
    outcomes = np.asarray(list(by_game.values()))
    rng = np.random.default_rng(43)
    sums = outcomes[rng.integers(len(outcomes), size=(2000, len(outcomes)))].sum(axis=1)
    intervals = np.quantile(
        sums[:, 1:] / sums[:, :1], [0.025, 0.975], axis=0
    ).T.tolist()
    return {
        "groups": metrics,
        "game_bootstrap_ci95": dict(zip(("top1", "sample_match"), intervals)),
        "probe_by_group": {
            k: dict(
                zip(
                    ("human_200cp", "clone_200cp", "probe_top1", "clone_best_mass"),
                    np.mean(v, axis=0).tolist(),
                )
            )
            for k, v in probe_stats.items()
        },
        "rates": {
            k: {"human": a / n, "clone": b / n, "n": n}
            for k, (a, b, n) in behaviors.items()
        },
        "frequency_check": {
            "positions": len(gaps),
            "decisions": sum(n for n, _ in gaps),
            "weighted_tv": sum(n * v for n, v in gaps) / sum(n for n, _ in gaps)
            if gaps
            else None,
        },
    }


def fit(db, root, splits, paths):
    X, chosen, sizes = load_group(paths["train"])
    y = np.zeros(len(X), dtype=np.uint8)
    y[np.cumsum(sizes) - sizes + chosen] = 1
    model = CatBoostClassifier(
        iterations=450,
        depth=8,
        learning_rate=0.13,
        random_seed=42,
        thread_count=6,
        verbose=100,
        allow_writing_files=False,
    )
    model.fit(X, y)
    del X, y
    book = repertoire(db, splits["train"])
    X, chosen, sizes = load_group(paths["calibration"])
    decisions_dev = alternatives(db, splits["calibration"], book)
    options = []
    for trees in (150, 300, 450):
        raw = model.predict(
            X, prediction_type="RawFormulaVal", ntree_end=trees, thread_count=6
        )
        temp, losses = calibrate(raw, decisions_dev, sizes, chosen)
        options.append((losses[temp], trees, temp))
    _, trees, temp = min(options)
    model.shrink(trees)
    policy = {
        "schema": 1,
        "features": FEATURES,
        "user": "nk_martin",
        "temperature": temp,
        "positions": book,
    }
    with tempfile.TemporaryDirectory() as directory:
        cbm = Path(directory) / "model.cbm"
        model.save_model(str(cbm))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
            bundle.write(cbm, "model.cbm")
            bundle.writestr("policy.json", json.dumps(policy, separators=(",", ":")))
    model_bytes = buffer.getvalue()
    X, chosen, sizes = load_group(paths["validation"])
    raw = model.predict(X, prediction_type="RawFormulaVal", thread_count=6)
    report = audit(
        raw, X, alternatives(db, splits["validation"], book), sizes, chosen, temp
    )
    report.update(
        {
            "model_sha256": digest(model_bytes),
            "temperature": temp,
            "trees": trees,
            "calibration_candidates": options,
            "train_positions": len(book),
            "split_sizes": {k: len(v) for k, v in splits.items()},
            "feature_importance": dict(
                zip(FEATURES, model.feature_importances_.tolist())
            ),
        }
    )
    atomic_write(root / "clone.zip", model_bytes)
    write_json(root / "splits.json", splits)
    write_json(root / "validation.json", report)
    print(json.dumps(report["groups"]["all"]), flush=True)
