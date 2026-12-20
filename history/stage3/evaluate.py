"""Métricas de identificación, calibración, conducta y bootstrap por partida."""

from collections import defaultdict

import chess
import numpy as np

from engine.personal import position_key
from engine.style_features import FEATURES, phase
from .audit import context
from .model import COL, calibration_matrix

PHASES = ("opening", "middle", "ending")
NAMES = ("all", "opening", "middle", "ending")


def candidate_probabilities(candidate, data, raw=None):
    rows, sizes = data["rows"], data["sizes"]
    if raw is None:
        raw = candidate.raw(rows)
    matrix, _ = calibration_matrix(raw, rows, sizes, candidate.profile, data["loss"], data["tactical"])
    logits = np.split(matrix @ candidate.weights, sizes.cumsum()[:-1])
    return [candidate.mix_book(q, key, r["options"])
            for q, key, r in zip(logits, data["keys"], data["records"])]


def labels(games, book):
    for game in games:
        for r in game["records"]:
            actual, rows = r["actual"], r["rows"]
            row = rows[actual]
            board = chess.Board(r["fen"])
            stage = PHASES[row[COL["phase"]]]
            count = book.get(position_key(r["fen"]), [0])[0]
            piece = chess.piece_name(row[COL["piece"]].item())
            color = "white" if board.turn else "black"
            family, balance, pieces = context(board)
            lock = "locked" if rows[0, len(FEATURES) + 10] >= 2 else "open"
            known = "book" if count >= 2 else "singleton" if count else "unseen"
            yield ("all", stage, known, f"{known}_{stage}", f"piece_{piece}", color,
                   f"structure_{lock}", f"material_{family}", f"balance_{balance}"), (family, balance, pieces)


def metric_rows(probabilities, data):
    result = []
    for p, r in zip(probabilities, data["records"]):
        if not np.all(np.isfinite(p)) or np.any(p < 0) or not np.isclose(np.sum(p), 1):
            raise ValueError("Distribución inválida")
        j = r["actual"]
        rank = int(np.flatnonzero(np.argsort(-p, kind="stable") == j)[0]) + 1
        loss = np.minimum(r["loss"], 1000)
        result.append([p[j], rank == 1, rank <= 3, rank <= 5, -np.log(max(p[j], 1e-12)),
            np.dot(p, p) + 1 - 2*p[j], p.max(), p[j] == 0,
            loss[j], p @ loss, loss[j] >= 100, p @ (loss >= 100),
            loss[j] >= 200, p @ (loss >= 200)])
    return np.asarray(result)


def aggregate(rows):
    if not len(rows):
        return dict(n=0)
    names = ("mean_p", "top1", "top3", "top5", "log_loss", "brier", "confidence", "zero_probability",
             "human_cpl", "model_cpl", "human_loss100", "model_loss100", "human_loss200", "model_loss200")
    stats = dict(zip(names, rows.mean(axis=0).tolist()))
    bins = []
    for lo in np.arange(10) / 10:
        subset = rows[(rows[:, 6] >= lo) & ((rows[:, 6] < lo + 0.1) | (lo >= 0.9))]
        if len(subset):
            bins.append(dict(n=len(subset), confidence=float(subset[:, 6].mean()), accuracy=float(subset[:, 1].mean())))
    return dict(n=len(rows), **stats, ece=sum(
        item["n"] * abs(item["accuracy"] - item["confidence"]) for item in bins) / len(rows), reliability=bins)


def report(probabilities, games, data, book, bucket_labels=None):
    scores = metric_rows(probabilities, data)
    by_bucket = defaultdict(list)
    records = bucket_labels if bucket_labels is not None else list(labels(games, book))
    for i, (buckets, _) in enumerate(records):
        for label in buckets:
            by_bucket[label].append(i)
    return {k: aggregate(scores[v]) for k, v in sorted(by_bucket.items())}, scores


def behavior(probabilities, games, data, book):
    """Elección humana y masa esperada condicionadas a que la opción exista."""
    totals = defaultdict(lambda: np.zeros(3))
    for p, r, (buckets, condition) in zip(probabilities, data["records"], labels(games, book)):
        rows, actual, loss = r["rows"], r["actual"], r["loss"]
        piece, victim = rows[:, COL["piece"]], rows[:, COL["victim"]]
        capture = victim > 0
        safe = loss < 100
        potential_reply = (rows[:, COL["target_attackers"]] > 0) & capture
        acts = dict(capture=capture, check=rows[:, COL["check"]] > 0,
            queen_trade=(piece == 5) & (victim == 5), rook_trade=(piece == 4) & (victim == 4),
            bishop_for_knight=(piece == 3) & (victim == 2), pawn_exchange=(piece == 1) & (victim == 1),
            bishop_pair_removed=(victim == 3) & (rows[:, len(FEATURES) + 7] >= 2),
            recapturable=potential_reply, simplify_to_ending=(rows[:, COL["pieces"]] == 13) & capture,
            king_activity=piece == 6, passed_pawn=rows[:, COL["passed_pawn"]] > 0,
            promote=rows[:, COL["promotion"]] > 0, offer=rows[:, COL["material_offer"]] > 0,
            castle=rows[:, COL["castle"]] > 0, development=rows[:, COL["development"]] > 0,
            rook_open_file=rows[:, COL["rook_open_file"]] > 0)
        for name, mask in acts.items():
            for suffix, opportunity in (("", mask), ("_within100cp", mask & safe)):
                if opportunity.any():
                    for group in ("all", buckets[1], f"{buckets[1]}_{condition[0]}_{condition[1]}",
                                  f"{buckets[1]}_{buckets[6]}", f"{buckets[1]}_{buckets[8]}",
                                  f"{buckets[1]}_{buckets[5]}"):
                        totals[(group, name + suffix)] += [1, int(opportunity[actual]), p @ opportunity]
    return {f"{group}.{name}": dict(n=int(n), human=h/n, model=m/n, gap=(m-h)/n)
            for (group, name), (n, h, m) in sorted(totals.items())}


def paired(candidate, reference, games, seed=31031):
    sizes = [len(g["records"]) for g in games]
    cuts = np.r_[0, np.cumsum(sizes)[:-1]]
    differences = np.add.reduceat(candidate - reference, cuts, axis=0)
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(sizes), size=(4000, len(sizes)))
    stats = differences[samples].sum(axis=1) / np.asarray(sizes)[samples].sum(axis=1, keepdims=True)
    return {key: dict(delta=float((candidate[:, idx]-reference[:, idx]).mean()),
                      ci95=np.quantile(stats[:, idx], [0.025, .975]).tolist())
            for key, idx in (("top1", 1), ("mean_p", 0), ("log_loss", 4))}


def decompose_endings(human_games, simulated):
    """Descomposición en soporte común. Compara decisiones con oportunidad legal."""
    real = defaultdict(lambda: defaultdict(int))
    synthetic = defaultdict(lambda: defaultdict(int))
    for row in simulated:
        synthetic[tuple(row[:3])][row[3]] = row[4]
    for game in human_games:
        for r in game["records"]:
            board = chess.Board(r["fen"])
            if phase(board) != 2:
                continue
            totals = real[context(board)]
            totals["n"] += 1
            for event, mask in (("capture", r["rows"][:, COL["victim"]] > 0),
                                ("check", r["rows"][:, COL["check"]] > 0)):
                totals[event] += int(mask[r["actual"]])
                totals[f"{event}_available"] += int(mask.any())
    common = [k for k in real.keys() & synthetic.keys() if real[k]["n"] >= 5 and synthetic[k]["n"] >= 5]
    n_real, n_sim = (sum(d[k]["n"] for k in common) for d in (real, synthetic))
    result = dict(n_human=sum(v["n"] for v in real.values()), n_sim=sum(v["n"] for v in synthetic.values()),
                  common_n_human=n_real, common_n_sim=n_sim, strata=len(common), events={})
    for event in ("capture", "check"):
        human = sum(real[k][event] for k in common) / n_real
        sim = sum(synthetic[k][event] for k in common) / n_sim
        standardized = sum(real[k]["n"] * synthetic[k][event] / synthetic[k]["n"] for k in common) / n_real
        opportunity = f"{event}_available"
        human_available = sum(real[k][opportunity] for k in common) / n_real
        sim_available = sum(real[k]["n"] * synthetic[k][opportunity] / synthetic[k]["n"] for k in common) / n_real
        result["events"][event] = dict(human=human, simulated=sim, simulated_standardized=standardized,
            composition=sim-standardized, residual=standardized-human,
            human_availability=human_available, simulated_standardized_availability=sim_available,
            human_given_available=human/human_available,
            simulated_given_available_standardized=standardized/sim_available)
    return result
