"""Capa de habitos de produccion reutilizable y candidato servible de etapa 4.

La asimetria de la etapa 3 consistia en calibrar a los candidatos con puro
log-loss mientras el control usaba el objetivo de produccion
(``fit_habits_param``: log-loss, recompensa a mean_p y momentos). Este modulo
precomputa una sola vez por fold los componentes independientes del candidato
(motivos de habitos, banderas e interacciones con la perdida) y ensambla el
diseno extendido de produccion para cada candidato, de modo que control y
candidatos comparten exactamente el mismo objetivo de calibracion.
"""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import chess
import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker
from scipy.optimize import minimize

from engine.habits import design_extended, flags, motifs
from engine.personal import position_key
from engine.probe import losses
from engine.style_features import candidates, tactical_values
from history.archive import atomic_write
from history.stage3.model import Candidate, calibration_matrix


def components(data, prefs):
    """Componentes del diseno de habitos independientes del candidato, por decision."""
    losses = np.split(data["loss"], np.cumsum(data["sizes"])[:-1])
    output = []
    for record, loss in zip(data["records"], losses):
        board = chess.Board(record["fen"])
        moves = [chess.Move.from_uci(u) for u in record["options"]]
        motif_values = np.asarray(
            [[prefs.get(k, 0.0) for k in keys] for keys in motifs(board, moves)], dtype=float)
        fl = flags(record["rows"]).astype(float)
        ll = np.log1p(loss / 50)
        extra = np.column_stack((
            loss >= 100, loss >= 200, ll * fl[:, 3], ll * fl[:, 0],
            ll * fl[:, 2], ll * fl[:, 5], ll * fl[:, 8], ll * fl[:, 9]))
        output.append(dict(motifs=motif_values, flags=fl, extra=extra, ll=ll, loss=loss))
    return output


def assemble(comp_blocks, base_split, raw_split):
    """Ensambla el mismo diseno que ``engine.habits.design_extended`` por decision."""
    return [np.column_stack((base - base.max(), raw - raw.max(), comp["ll"],
                             comp["motifs"], comp["flags"], comp["extra"]))
            for comp, base, raw in zip(comp_blocks, base_split, raw_split)]


def fit_weights(blocks, chosen, losses, keep, top1_w=4.0, moment_w=30.0, reg=0.012):
    """Objetivo de produccion (``fit_habits_param``) sobre bloques ya ensamblados."""
    xs = [b for b, k in zip(blocks, keep) if k]
    sizes = np.array([len(x) for x in xs])
    picked = [c for c, k in zip(chosen, keep) if k]
    loss_fit = np.concatenate([l for l, k in zip(losses, keep) if k])
    x = np.concatenate(xs).astype(float)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    chosen_idx = starts + np.array(picked)
    style = np.column_stack((loss_fit >= 100, loss_fit >= 200,
                             np.minimum(loss_fit, 500) / 500, x[:, 6:]))
    prior = np.zeros(x.shape[1])
    prior[0] = 1.0

    def objective(w):
        logits = x @ w
        e = np.exp(logits - np.repeat(np.maximum.reduceat(logits, starts), sizes))
        p = e / np.repeat(np.add.reduceat(e, starts), sizes)
        gap = (p @ style) / len(sizes) - style[chosen_idx].mean(axis=0)
        return (-np.log(np.maximum(p[chosen_idx], 1e-50)).mean()
                - top1_w * p[chosen_idx].mean()
                + moment_w * float(gap @ gap)
                + reg * float(((w - prior) ** 2).sum()))

    bounds = [(0.5, 2.8), (0.05, 2.0)] + [(-2, 2)] * (x.shape[1] - 2)
    result = minimize(objective, prior, method="L-BFGS-B", bounds=bounds)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


@dataclass
class HabitCandidate:
    """Arbol guardado + calibracion de perfil + capa de habitos, servible y simulable."""

    trees: list
    configuration: dict
    profile: dict
    base_weights: np.ndarray
    habit_weights: np.ndarray
    book: dict
    prefs: dict
    name: str = ""
    top1_w: float = 4.0

    def _base(self):
        return Candidate(self.trees, self.configuration, self.profile,
                         self.base_weights, self.book)

    def probabilities(self, board, previous=None):
        moves = list(board.legal_moves)
        if len(moves) <= 1:
            return moves, np.ones(len(moves)), False
        candidate = self._base()
        key = position_key(board.fen())
        in_book = bool(self.book.get(key, [0])[0] >= 2)
        if previous is None and board.move_stack:
            previous = board.peek()
        rows = np.asarray(candidates(board, moves, previous))
        from history.stage3.model import stage_rows
        rows = stage_rows(board, moves, rows)
        raw = candidate.raw(rows)
        # El diseno de habitos usa la perdida real siempre (como en produccion y
        # en el ensamblado de entrenamiento), aunque el perfil no la use en la base.
        loss = losses(board, moves)
        tactical = tactical_values(board, moves) if self.profile["tactical"] else np.zeros(len(moves))
        matrix, _ = calibration_matrix(raw, rows, np.array([len(moves)]), self.profile, loss, tactical)
        base = matrix @ self.base_weights
        design = design_extended(base, raw, loss, rows, board, moves, self.prefs)
        scores = design @ self.habit_weights
        return moves, candidate.mix_book(scores, key, [m.uci() for m in moves]), in_book

    def save(self, path):
        output = BytesIO()
        meta = dict(configuration=self.configuration, profile=self.profile,
                    base_weights=self.base_weights.tolist(),
                    habit_weights=self.habit_weights.tolist(), book=self.book,
                    prefs=self.prefs, name=self.name, top1_w=self.top1_w,
                    count=len(self.trees))
        with TemporaryDirectory() as tmp, ZipFile(output, "w", ZIP_DEFLATED) as bundle:
            for i, tree in enumerate(self.trees):
                native = Path(tmp) / f"tree-{i}.cbm"
                tree.save_model(str(native))
                bundle.write(native, native.name)
            bundle.writestr("habit.json", json.dumps(meta))
        atomic_write(Path(path), output.getvalue())

    @classmethod
    def load(cls, path):
        with ZipFile(path) as bundle:
            data = json.loads(bundle.read("habit.json"))
            trees = []
            for i in range(data["count"]):
                tree = CatBoostClassifier() if data["configuration"]["loss"] == "Logloss" else CatBoostRanker()
                tree.load_model(stream=BytesIO(bundle.read(f"tree-{i}.cbm")))
                trees.append(tree)
        return cls(trees, data["configuration"], data["profile"],
                   np.asarray(data["base_weights"], dtype=float),
                   np.asarray(data["habit_weights"], dtype=float),
                   data["book"], data["prefs"], data.get("name", ""), data.get("top1_w", 4.0))
