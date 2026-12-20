"""Parche mínimo para ``Candidate.raw`` con modelos de ranking de CatBoost.

``CatBoostRanker.predict`` no acepta ``prediction_type`` (catboost 1.2.10) y
devuelve directamente el margen crudo; ``Candidate.raw`` lo pasaba en todas las
llamadas y abortaba los experimentos ``QuerySoftMax``/``PairLogit``. La
corrección vive en este módulo, y no en ``model.py``, porque ``protocol.json`` y
``cache-provenance.json`` congelan el SHA-256 de ``model.py``. Así la reanudación
conserva exactamente los artefactos de validación de Codex.

``history.stage3.__init__`` aplica el parche al importar el paquete, de modo que
entrenamiento, evaluación y simulación usan la misma ruta de predicción.
"""

import numpy as np
from catboost import CatBoostRanker

from engine.style_features import FEATURES

from .model import COL, Candidate


def _predict(tree, matrix):
    if isinstance(tree, CatBoostRanker):
        scores = tree.predict(matrix, thread_count=1)
    else:
        scores = tree.predict(matrix, prediction_type="RawFormulaVal", thread_count=1)
    return np.asarray(scores, dtype=float).reshape(-1)


def raw(self, rows):
    x = rows if self.configuration["rich"] else rows[:, :len(FEATURES)]
    prediction = _predict(self.trees[0], x)
    if len(self.trees) > 1:
        for index in (1, 2):
            mask = rows[:, COL["phase"]] == index
            if mask.any():
                prediction[mask] = _predict(self.trees[index], x[mask])
    return prediction


Candidate.raw = raw
