"""Política de imitación de nk_martin. Elige según probabilidades personales."""

import hashlib
import io
import json
import random
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from .style_features import FEATURES, candidates, tactical_values
from .style_extra import ADJUSTMENT_ID, load_adjustment, reweight
from .style_four_hours import apply as apply_four_hours, load as load_four_hours
from .tactical_guard import safeguarded_choice
from .queen_endgame import closing_move

MODEL = Path(__file__).resolve().parents[1] / "data/nk_martin/clone.zip"


ACTIVE = MODEL.parent / "style-v2" / "active.zip"


@dataclass
class PersonalDecision:
    move: object
    observations: int
    probability: float
    time_ms: float
    closing: bool = False

    def as_dict(self):
        source = (
            "repertoire"
            if self.observations >= 2
            else ("blend" if self.observations else "model")
        )
        return {
            "source": "queen_endgame" if self.closing else source,
            "book": self.observations >= 2,
            "observations": self.observations,
            "probability": round(self.probability, 6),
            "time_ms": round(self.time_ms, 1),
            "score": None,
            "nodes": 0,
            "depth": 0,
        }


def position_key(fen):
    return " ".join(fen.split()[:4])


def sampling_features(raw, rows, temperature, tactical):
    col = lambda name: rows[:, FEATURES.index(name)]
    return np.column_stack(
        (
            np.asarray(raw) / temperature,
            col("victim") > 0,
            col("check"),
            col("piece") == 1,
            col("material_offer"),
            col("development"),
            col("recapture"),
            col("castle"),
            col("piece") == 6,
            tactical,
        )
    )


def distribution(scores, moves, counts, temperature, singleton_beta=1.0):
    logits = np.asarray(scores, dtype=float) / temperature
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    if counts:
        empirical = np.asarray([counts.get(m, 0) for m in moves], dtype=float)
        n = empirical.sum()
        if n >= 2:
            return empirical / n
        if n:
            return (weights + singleton_beta * empirical) / (1 + singleton_beta)
    return weights


class PersonalEngine:
    def __init__(self, path=None, seed=None):
        self.rng = random.Random(seed)
        model_path = Path(path or (ACTIVE if ACTIVE.exists() else MODEL))
        payload = model_path.read_bytes()
        self.sha256 = hashlib.sha256(payload).hexdigest()
        self._extra_style = load_adjustment(model_path, self.sha256)
        self.style_adjustment = ADJUSTMENT_ID if self._extra_style is not None else None
        self._four_hour_weights = load_four_hours(model_path, self.sha256, self.style_adjustment)
        self.style_adjustment_4h = "personal-extra-4h-v1" if self._four_hour_weights is not None else None
        self.style_adjustment_6h = None
        if self._four_hour_weights is not None:
            from .style_six_hours import load_candidate
            six_hour = load_candidate(model_path)
            if six_hour is not None:
                self._four_hour_weights = six_hour
                self.style_adjustment_6h = "personal-extra-6h-v1"
        self.style_adjustment_6h05 = None
        if self.style_adjustment_6h is not None:
            from .style_six_hours_five import load_candidate as load_continuation
            final = load_continuation(model_path)
            if final is not None:
                self._four_hour_weights = final
                self.style_adjustment_6h05 = "personal-extra-6h05-v1"
        self.style_adjustment_6h15 = None
        if self.style_adjustment_6h05 is not None:
            from .style_six_hours_fifteen import load_candidate as load_final_continuation
            updated = load_final_continuation(model_path)
            if updated is not None:
                self._four_hour_weights = updated
                self.style_adjustment_6h15 = "personal-extra-6h15-v1"
        with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
            self.policy = json.loads(bundle.read("policy.json"))
            if (
                FEATURES[: len(self.policy["features"])] != self.policy["features"]
                or self.policy["user"] != "nk_martin"
            ):
                raise ValueError("Modelo incompatible con los rasgos o el usuario")
            self.model = CatBoostClassifier()
            self.model.load_model(stream=io.BytesIO(bundle.read("model.cbm")))
            self.extra_models = []
            for extra in ("model2.cbm", "model3.cbm"):
                if extra in bundle.namelist():
                    extra_model = CatBoostClassifier()
                    extra_model.load_model(stream=io.BytesIO(bundle.read(extra)))
                    self.extra_models.append(extra_model)

    def _model_scores(self, board, moves, previous=None, trace=None):
        """Pila CatBoost -> muestreo -> riesgo -> habitos (sin repertorio)."""
        if previous is None and board.move_stack:
            previous = board.peek()
        rows = np.asarray(candidates(board, moves, previous))
        model_rows = rows[:, : len(self.policy["features"])]
        scores = self.model.predict(
            model_rows, prediction_type="RawFormulaVal", thread_count=1
        )
        if self.extra_models:
            scores = np.mean(
                [scores]
                + [
                    extra.predict(
                        model_rows, prediction_type="RawFormulaVal", thread_count=1
                    )
                    for extra in self.extra_models
                ],
                axis=0,
            )
        layered = False
        if "sampling_weights" in self.policy:
            raw = scores
            signals = sampling_features(
                scores,
                rows,
                self.policy["temperature"],
                tactical_values(board, moves),
            )
            scores = signals @ self.policy["sampling_weights"]
            layered = True
            if "risk_weights" in self.policy:
                from .probe import losses, risk_features

                loss = losses(board, moves)
                features = np.column_stack(
                    (
                        scores - scores.max(),
                        risk_features(loss, rows),
                    )
                )
                scores = features @ self.policy["risk_weights"]
                if trace is not None:
                    trace.update(base=scores, raw=raw, loss=loss, rows=rows)
                if "habit_weights" in self.policy:
                    from .habits import design, design_extended

                    weights = self.policy["habit_weights"]
                    matrix = (
                        design_extended(scores, raw, loss, rows, board, moves,
                                        self.policy["habits"])
                        if len(weights) > 16
                        else design(scores, raw, loss, rows, board, moves,
                                    self.policy["habits"])
                    )
                    scores = matrix @ weights
                    scales = self.policy.get("phase_scales")
                    if scales:
                        from .style_features import phase

                        scores = scores * scales[phase(board)]
        return scores, layered

    def probabilities(self, board, *, trace=None, previous=None):
        moves = list(board.legal_moves)
        if not moves:
            return moves, [], False
        uci = [m.uci() for m in moves]
        key = position_key(board.fen())
        counts = self.policy["positions"].get(key, {})
        book = sum(counts.get(m, 0) for m in uci) >= 2
        beta = self.policy.get("singleton_beta", 1.0)
        if book:
            recent = self.policy.get("recent_book", {}).get(key)
            source = recent if recent else counts
            mass = np.array([source.get(m, 0.) for m in uci], dtype=float)
            alpha = self.policy.get("book_alpha", 0.0)
            if mass.sum() > 0 and not alpha:
                return moves, mass / mass.sum(), book
            scores, layered = self._model_scores(board, moves, previous, trace)
            temp = 1.0 if layered else self.policy["temperature"]
            if mass.sum() > 0 and alpha:
                model_p = distribution(scores, uci, {}, temp)
                return moves, (mass + alpha * model_p) / (mass.sum() + alpha), book
            return moves, distribution(scores, uci, counts, temp, beta), book
        scores, layered = self._model_scores(board, moves, previous, trace)
        temp = 1.0 if layered else self.policy["temperature"]
        baseline = distribution(scores, uci, counts, temp, beta)
        weights = reweight(board, moves, baseline, self._extra_style)
        if self._four_hour_weights is not None:
            weights = apply_four_hours(board, moves, weights, self._four_hour_weights)
        return moves, weights, book

    def choose_move(self, board):
        start = time.perf_counter()
        conversion = closing_move(board)
        if conversion is not None:
            return PersonalDecision(conversion, 0, 1.0, (time.perf_counter() - start) * 1000, closing=True)
        trace = {}
        moves, probabilities, _ = self.probabilities(board, trace=trace)
        index = (
            self.rng.choices(range(len(moves)), weights=probabilities, k=1)[0]
            if moves
            else None
        )
        probability = 0.0
        if moves:
            index, probability = safeguarded_choice(board, moves, probabilities, index, self.rng, trace.get("loss"))
        observations = sum(
            self.policy["positions"].get(position_key(board.fen()), {}).values()
        )
        return PersonalDecision(
            moves[index] if moves else None,
            observations,
            probability,
            (time.perf_counter() - start) * 1000,
        )
