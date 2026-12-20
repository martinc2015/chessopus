import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np
from catboost import CatBoostClassifier

from engine.habits import design_extended, motifs
from engine.style_features import FEATURES, candidates
from history.stage3.model import stage_rows
from history.stage4.habit import HabitCandidate, assemble, components
from history.stage4.run import gate


class Stage4Tests(unittest.TestCase):
    def test_assembly_matches_production_design(self):
        board = chess.Board()
        moves = list(board.legal_moves)
        rows = stage_rows(board, moves, np.asarray(candidates(board, moves)))
        loss = np.linspace(0, 190, len(moves))
        prefs = {next(iter(motifs(board, moves)))[0]: 0.7}
        data = dict(records=[dict(fen=board.fen(), options=[m.uci() for m in moves],
                                  actual=0, rows=rows)],
                    sizes=np.array([len(moves)]), loss=loss, tactical=np.zeros(len(moves)))
        base = np.linspace(2, -1, len(moves))
        raw = np.linspace(1, -2, len(moves))
        assembled = assemble(components(data, prefs), [base], [raw])[0]
        expected = design_extended(base, raw, loss, rows, board, moves, prefs)
        np.testing.assert_allclose(assembled, expected)
        self.assertEqual(assembled.shape[1], 24)

    def test_gate_requires_all_components(self):
        def bucket(top1, mean_p):
            return dict(top1=top1, mean_p=mean_p)

        control = {"all": bucket(0.50, 0.40), "unseen_opening": bucket(0.5, 0.4),
                   "unseen_middle": bucket(0.5, 0.4), "unseen_ending": bucket(0.5, 0.4)}
        good = {"all": bucket(0.51, 0.41), "unseen_opening": bucket(0.5, 0.4),
                "unseen_middle": bucket(0.5, 0.4), "unseen_ending": bucket(0.5, 0.4)}
        bad_phase = {"all": bucket(0.51, 0.41), "unseen_opening": bucket(0.5, 0.38),
                     "unseen_middle": bucket(0.5, 0.4), "unseen_ending": bucket(0.5, 0.4)}
        self.assertTrue(gate(good, control))
        self.assertFalse(gate(bad_phase, control))

    def test_habit_bundle_roundtrip(self):
        x = np.random.default_rng(7).normal(size=(30, len(FEATURES)))
        y = (np.arange(30) % 2).astype(int)
        tree = CatBoostClassifier(iterations=2, depth=2, verbose=False, allow_writing_files=False)
        tree.fit(x, y)
        candidate = HabitCandidate([tree], {"loss": "Logloss", "rich": False},
                                   {"tactical": False, "style": "none", "moments": 0, "book": 0},
                                   np.array([1.25]), np.linspace(-0.1, 0.1, 24), {}, {"k": 0.5},
                                   "test", 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.habit.zip"
            candidate.save(path)
            loaded = HabitCandidate.load(path)
        np.testing.assert_allclose(loaded.base_weights, [1.25])
        np.testing.assert_allclose(loaded.habit_weights, candidate.habit_weights)
        self.assertEqual(loaded.prefs, {"k": 0.5})


if __name__ == "__main__":
    unittest.main()
