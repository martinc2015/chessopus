"""Predicción de jugadas legales y calibración sobre decisiones humanas."""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import chess
import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.optimize import minimize

from engine.personal import position_key
from engine.probe import losses
from engine.style_features import FEATURES, candidates, phase, tactical_values
from history.archive import atomic_write

COL = {name: i for i, name in enumerate(FEATURES)}
PROFILES = {
    "raw": dict(tactical=False, style="none", moments=0, book=0),
    "smoothed": dict(tactical=False, style="none", moments=0, book=0.35),
    "static": dict(tactical=False, style="global", moments=0, book=0.35),
    "stockfish": dict(tactical=True, style="none", moments=0, book=0.35),
    "specialized": dict(tactical=True, style="phase", moments=0, book=0.35),
    "behavior": dict(tactical=True, style="context", moments=15, book=0.35),
}


def pawn_state(board):
    mine, theirs = (board.pieces_mask(chess.PAWN, color) for color in (board.turn, not board.turn))
    occupied, locked, islands = 0, 0, 0
    for file, mask in enumerate(chess.BB_FILES):
        if mine & mask:
            flag = 1 << file
            occupied |= flag
            islands += not bool(occupied & (flag >> 1))
    advanced = (mine << 8) if board.turn else (mine >> 8)
    locked = (advanced & theirs).bit_count()
    return occupied, locked, islands


def stage_rows(board, moves, base):
    """Contexto anterior a la decisión, más geometría y oportunidades legales."""
    us = board.turn
    occupied, locked, islands = pawn_state(board)
    piece, victim = base[:, COL["piece"]], base[:, COL["victim"]]
    capture, check = victim > 0, base[:, COL["check"]]
    white_king = board.king(us)
    end = phase(board) == 2
    counts = [len(board.pieces(p, c)) for c in (us, not us) for p in range(1, 6)]
    gain = [chess.square_distance(m.from_square, chess.D4) - chess.square_distance(m.to_square, chess.D4)
            + chess.square_distance(m.from_square, chess.E5) - chess.square_distance(m.to_square, chess.E5)
            for m in moves]
    adjacent = [chess.square_distance(m.to_square, white_king) <= 2 for m in moves]
    return np.column_stack((base, np.tile([*counts, locked, islands, len(moves), capture.sum(), check.sum()], (len(moves), 1)),
        gain, adjacent, np.asarray([bool(occupied & (1 << chess.square_file(m.to_square))) for m in moves]),
        (piece == 5) & (victim == 5), (piece == 4) & (victim == 4), (piece == 3) & (victim == 2),
        (piece == 1) & (victim == 1), (piece == 6) & end,
        np.where(capture, base[:, COL["pieces"]] - 1, base[:, COL["pieces"]]) <= 12)).astype(np.int16)


def grouped_softmax(logits, sizes):
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    e = np.exp(logits - np.repeat(np.maximum.reduceat(logits, offsets), sizes))
    return e / np.repeat(np.add.reduceat(e, offsets), sizes)


def learn_weights(matrix, sizes, chosen, moments=None, moment_weight=0, ridge=0.003):
    """Log-verosimilitud de la elección entre todas las jugadas legales."""
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    actual = offsets + chosen
    prior = np.zeros(matrix.shape[1])
    prior[0] = 1
    moment_target = moments[actual].mean(axis=0) if moments is not None else None

    def objective(w):
        score = matrix @ w
        p = grouped_softmax(score, sizes)
        loss = -np.log(np.maximum(p[actual], 1e-35)).mean()
        delta = w - prior
        loss += ridge * (delta @ delta)
        error = p.copy()
        error[actual] -= 1
        if moment_target is not None:
            gap = (p @ moments) / len(sizes) - moment_target
            loss += moment_weight * (gap @ gap)
            v = moments @ gap
            center = np.add.reduceat(p * v, offsets)
            error += 2 * moment_weight * p * (v - np.repeat(center, sizes))
        return float(loss), matrix.T @ error / len(sizes) + (2 * ridge) * delta

    result = minimize(objective, prior, jac=True, method="L-BFGS-B",
        bounds=[(0.05, 8.0)] + [(-5.0, 5.0)] * (len(prior) - 1),
        options={"maxiter": 130, "ftol": 1e-9})
    if not np.isfinite(result.fun):
        raise ValueError(result.message)
    return result.x


def indicators(rows):
    piece, victim = rows[:, COL["piece"]], rows[:, COL["victim"]]
    return np.column_stack((victim > 0, rows[:, COL["check"]], rows[:, COL["material_offer"]],
        rows[:, COL["recapture"]], (piece == 5) & (victim == 5), (piece == 4) & (victim == 4),
        (piece == 3) & (victim == 2), (piece == 1) & (victim == 1), piece == 6,
        rows[:, COL["passed_pawn"]], rows[:, COL["castle"]], rows[:, COL["development"]]))


def calibration_matrix(raw, rows, sizes, profile, loss=None, tactical=None):
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    raw = raw - np.repeat(np.maximum.reduceat(raw, offsets), sizes)
    cols = [raw]
    flags = indicators(rows)
    stage = rows[:, COL["phase"]]
    if profile["tactical"]:
        risk = np.log1p(loss / 50)
        cols.extend((risk, loss >= 100, loss >= 200, tactical))
    if profile["style"] != "none":
        cols.extend((flags, rows[:, COL["exchange"]] / 9, rows[:, COL["enemy_capture_gain"]] / 9))
    if profile["style"] in ("phase", "context"):
        for sub in (stage == 0, stage == 2):
            cols.extend((sub * raw, sub * risk, flags * sub[:, None]))
    if profile["style"] == "context":
        for sub in (rows[:, COL["balance"]] >= 2, rows[:, COL["balance"]] <= -2,
                    rows[:, len(FEATURES) + 4] + rows[:, len(FEATURES) + 9] > 0,
                    rows[:, len(FEATURES) + 10] >= 2):
            cols.extend((sub * risk, flags[:, :9] * sub[:, None]))
    moments = None
    if profile["moments"]:
        quality = np.column_stack((loss >= 100, loss >= 200, np.minimum(loss, 500) / 500))
        moments = np.column_stack((flags, quality, flags * (stage == 2)[:, None],
                                   quality * (stage == 2)[:, None]))
    return np.column_stack(cols), moments


def fit_tree(config, rows, sizes, chosen, dates, workers):
    half = config["half"]
    weight = np.maximum(0.015, np.exp2((dates - dates.max()) / (half * 86400)))
    setup = dict(iterations=config["iterations"], depth=config["depth"], learning_rate=0.13,
        thread_count=workers, random_seed=42, verbose=False, allow_writing_files=False)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    label = np.zeros(len(rows), dtype=np.uint8)
    label[starts + chosen] = 1
    model_rows = rows if config["rich"] else rows[:, :len(FEATURES)]
    if config["loss"] == "Logloss":
        model = CatBoostClassifier(**setup)
        model.fit(model_rows, label, sample_weight=np.repeat(weight, sizes))
    else:
        model = CatBoostRanker(loss_function=config["loss"], **setup)
        model.fit(Pool(model_rows, label, group_id=np.repeat(np.arange(len(sizes)), sizes),
                       group_weight=np.repeat(weight, sizes)))
    return model


@dataclass
class Candidate:
    trees: list
    configuration: dict
    profile: dict
    weights: np.ndarray
    book: dict

    def raw(self, rows):
        x = rows if self.configuration["rich"] else rows[:, :len(FEATURES)]
        prediction = self.trees[0].predict(x, prediction_type="RawFormulaVal", thread_count=1)
        if len(self.trees) > 1:
            for index in (1, 2):
                mask = rows[:, COL["phase"]] == index
                if mask.any():
                    prediction[mask] = self.trees[index].predict(
                        x[mask], prediction_type="RawFormulaVal", thread_count=1)
        return prediction

    def mix_book(self, logits, key, uci):
        mass = self.book.get(key)
        if mass and self.profile["book"] == 0 and mass[0] >= 2:
            weights = np.array([mass[1].get(m, 0) for m in uci])
            return weights / weights.sum()
        logits = np.exp(logits - logits.max())
        logits /= logits.sum()
        if mass:
            count, book = mass
            weights = np.array([book.get(m, 0) for m in uci])
            alpha = self.profile["book"]
            share = count / (count + 2 * alpha) if count >= 2 else 0.5 / (1 + alpha)
            if weights.sum():
                logits = (1 - share) * logits + share * weights / weights.sum()
        return logits

    def probabilities(self, board, *, previous=None):
        moves = list(board.legal_moves)
        if len(moves) <= 1:
            return moves, np.ones(len(moves)), False
        key, uci = position_key(board.fen()), [m.uci() for m in moves]
        mass = self.book.get(key)
        in_book = bool(mass and mass[0] >= 2)
        if in_book and self.profile["book"] == 0:
            return moves, self.mix_book(np.zeros(len(moves)), key, uci), in_book
        if previous is None and board.move_stack:
            previous = board.peek()
        rows = stage_rows(board, moves, np.asarray(candidates(board, moves, previous)))
        values = (losses(board, moves), tactical_values(board, moves)) if self.profile["tactical"] else (None, None)
        matrix, _ = calibration_matrix(self.raw(rows), rows, np.array([len(moves)]), self.profile, *values)
        return moves, self.mix_book(matrix @ self.weights, key, uci), in_book

    def save(self, path):
        output = BytesIO()
        with TemporaryDirectory() as tmp, ZipFile(output, "w", ZIP_DEFLATED) as bundle:
            for i, tree in enumerate(self.trees):
                native = Path(tmp) / f"tree-{i}.cbm"
                tree.save_model(str(native))
                bundle.write(native, native.name)
            bundle.writestr("candidate.json", json.dumps(dict(configuration=self.configuration, profile=self.profile,
                weights=self.weights.tolist(), book=self.book, count=len(self.trees))))
        atomic_write(path, output.getvalue())

    @classmethod
    def load(cls, path):
        with ZipFile(path) as bundle:
            data = json.loads(bundle.read("candidate.json"))
            trees = []
            for i in range(data["count"]):
                tree = CatBoostClassifier() if data["configuration"]["loss"] == "Logloss" else CatBoostRanker()
                tree.load_model(stream=BytesIO(bundle.read(f"tree-{i}.cbm")))
                trees.append(tree)
        return cls(trees, data["configuration"], data["profile"], np.array(data["weights"]), data["book"])
