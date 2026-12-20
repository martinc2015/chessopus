"""Piloto de recuperación de posiciones cercanas, separado de la selección externa."""

from collections import defaultdict
import json
import time

import chess
import numpy as np

from engine.personal import PersonalEngine, position_key
from engine.style_features import phase
from history.archive import write_json
from . import OUT
from .data import arrays, ledger, read_games, repertoire, windows
from .evaluate import report
from .run import engine_probs

BYTE_COUNTS = np.asarray([i.bit_count() for i in range(256)], dtype=np.uint8)


def encoding(board):
    pieces = [board.pieces_mask(chess.PAWN, board.turn), board.pieces_mask(chess.PAWN, not board.turn),
              board.knights, board.bishops, board.rooks, board.queens, board.kings]
    return np.asarray(pieces, dtype=np.uint64)


def bucket(board):
    nonpawns = (board.occupied & ~(board.pawns | board.kings)).bit_count()
    return board.turn, phase(board), nonpawns // 3


class Index:
    def __init__(self, games):
        self.store = defaultdict(list)
        self.recent = games[-1]["date"]
        for game in games:
            for r in game["records"]:
                board = chess.Board(r["fen"])
                self.store[bucket(board)].append((encoding(board), r["options"][r["actual"]], game["date"]))
        self.index = {}
        for key, rows in self.store.items():
            boards, moves, dates = zip(*rows)
            self.index[key] = np.stack(boards), np.asarray(moves), np.asarray(dates)
        self.store.clear()

    def probabilities(self, record, counts=(24, 72)):
        board = chess.Board(record["fen"])
        positions = self.index.get(bucket(board))
        options = record["options"]
        uniform = np.zeros(len(options))
        if positions is None:
            return [uniform] * len(counts), 0
        positions, moves, dates = positions
        encoded = encoding(board)
        xor = np.bitwise_xor(positions, encoded)
        differences = BYTE_COUNTS[xor.view(np.uint8).reshape(*xor.shape, 8)].sum(axis=-1)
        distance = differences.sum(1) + 2 * differences[:, :2].sum(1)
        # La distancia manda sobre la fecha cuando las posiciones difieren.
        weighted = distance + (self.recent-dates) / (3650*86400)
        k = min(max(counts), len(distance))
        nearest = np.argpartition(weighted, k-1)[:k]
        nearest = nearest[np.argsort(weighted[nearest], kind="stable")]
        if distance[nearest[0]] > 18:
            return [uniform] * len(counts), 0
        output = []
        weights = np.exp(-0.3*distance[nearest].astype(float))
        for count in counts:
            candidates = moves[nearest[:count]]
            votes = np.asarray([(weights[:count] * (candidates == m)).sum() for m in options])
            output.append(votes/votes.sum() if votes.sum() else votes)
        return output, int(distance[nearest[0]])


def pilot(fold, timeline):
    root = OUT / f"fold-{fold['index']}"
    ctrl = root / "control.zip"
    if not ctrl.exists():
        return False
    train, calibration, selection = (read_games(timeline, fold[key]) for key in ("train", "calibration", "selection"))
    index = Index(train)
    book = repertoire(train, 90)
    engine = PersonalEngine(ctrl)
    candidate_sets = []
    for group in (calibration, selection):
        data = arrays(group, True)
        patterns, distance = [], []
        for r in data["records"]:
            if position_key(r["fen"]) in book or len(r["options"]) <= 1:
                patterns.append([None, None])
                distance.append(0)
            else:
                similarity, value = index.probabilities(r)
                patterns.append([prob if prob.any() else None for prob in similarity])
                distance.append(value)
        candidate_sets.append((data, engine_probs(engine, group), patterns, distance))
    (cal, p_cal, q_cal, _), (test, p_test, q_test, distances) = candidate_sets
    experiments = []
    for j, n in enumerate((24, 72)):
        for mix in (0.08, 0.18, 0.35):
            p = [(1-mix)*p+mix*q[j] if q[j] is not None else p for p, q in zip(p_cal, q_cal)]
            loss = float(np.mean([-np.log(max(1e-12, m[t])) for m, t in zip(p, cal["chosen"])]))
            p = [(1-mix)*p+mix*q[j] if q[j] is not None else p for p, q in zip(p_test, q_test)]
            metrics, _ = report(p, selection, test, book)
            experiments.append(dict(neighbors=n, weight=mix, calibration_logloss=loss,
                selection_all=metrics["all"], selection_unseen=metrics["unseen"],
                supported=sum(q[j] is not None for q in q_test)))
    base, _ = report(p_test, selection, test, book)
    selected = min(experiments, key=lambda r: r["calibration_logloss"])
    write_json(OUT / f"pilot-retrieval-{fold['index']}.json", dict(fold=fold, selected=selected,
        control_all=base["all"], control_unseen=base["unseen"], attempts=experiments,
        nearest_distance_mean=float(np.mean([d for d in distances if d]))))
    return True


def main():
    timeline = ledger()
    deadline = time.time() + 7*3600
    for fold in windows(timeline):
        path = OUT / f"pilot-retrieval-{fold['index']}.json"
        while not path.exists() and time.time() < deadline:
            if pilot(fold, timeline):
                break
            state = OUT / "state.json"
            if state.exists() and json.loads(state.read_bytes()).get("phase") in ("error", "interrupted", "budget_elapsed"):
                return
            time.sleep(15)


if __name__ == "__main__":
    main()
