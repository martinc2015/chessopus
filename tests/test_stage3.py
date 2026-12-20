import unittest

import chess
import numpy as np

from dashboard.stage3 import activity
from engine.style_features import FEATURES, candidates
from history.stage3.audit import context, history_metrics
from history.stage3.data import windows
from history.stage3.model import Candidate, grouped_softmax, learn_weights, stage_rows
from history.stage3.simulation import specs


class Stage3Tests(unittest.TestCase):
    def test_temporal_separation_and_ties(self):
        rows = [("id", timestamp, 1, "", "white") for timestamp in range(2115)]
        result = list(windows(rows))
        external = []
        for fold in result:
            for current, following in zip(
                ("train", "calibration", "selection"), ("calibration", "selection", "outer")
            ):
                self.assertEqual(fold[current][1], fold[following][0])
            external.extend(range(*fold["outer"]))
        self.assertEqual(len(external), len(set(external)))
        rows[1799] = rows[1800]
        with self.assertRaisesRegex(ValueError, "cronológicos"):
            list(windows(rows))

    def test_unique_real_rank_and_zero_book_mass(self):
        report = history_metrics([np.array([.5, .5, 0]), np.array([1., 0.])], [1, 1])
        self.assertEqual(report["top1"], 0)
        self.assertEqual(report["top1_optimistic"], .5)
        self.assertEqual(report["zero_probability"], 1)

    def test_calibration_normalizes_each_choice_set(self):
        scores = np.array([40., 32., 3., 12., -4.])
        sizes = np.array([2, 3])
        probabilities = grouped_softmax(scores, sizes)
        self.assertAlmostEqual(probabilities[:2].sum(), 1)
        self.assertAlmostEqual(probabilities[2:].sum(), 1)
        x = np.array([[0., 2.], [0., 0.], [0., -2.], [0., 0.], [0., 2.]])
        chosen = np.array([0, 2])
        weights = learn_weights(x, sizes, chosen, x, 2)
        self.assertGreater(weights[1], 0)

    def test_enriched_context_does_not_consume_human_move(self):
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
        fen = board.fen()
        moves = list(board.legal_moves)
        base = np.array(candidates(board, moves))
        matrix = stage_rows(board, moves, base)
        self.assertEqual(board.fen(), fen)
        np.testing.assert_array_equal(matrix[:, :len(FEATURES)], base)
        capture = moves.index(chess.Move.from_uci("e5d6"))
        self.assertEqual(matrix[capture, FEATURES.index("victim")], chess.PAWN)
        self.assertEqual(context(board)[0], "pawns")

    def test_book_keeps_support_when_smoothed(self):
        candidate = Candidate([], {}, {"book": .35}, np.zeros(1), {"key": [2, {"move1": 1.6}]})
        probabilities = candidate.mix_book(np.zeros(2), "key", ["move1", "move2"])
        self.assertAlmostEqual(sum(probabilities), 1)
        self.assertGreater(probabilities[1], 0)

    def test_selfplay_uses_different_seeds_and_other_games_pair_colors(self):
        starts = {i: [dict(phase=i)] for i in range(3)}
        matches = list(specs(120, starts))
        for left, right in zip(matches[::2], matches[1::2]):
            self.assertNotEqual(left["white"], right["white"])
            if left["opponent"] == "self":
                self.assertNotEqual(left["seed"], right["seed"])
            else:
                self.assertEqual(left["seed"], right["seed"])
        self.assertEqual({r["elo"] for r in matches if r["opponent"] == "stockfish"},
                         {1320, 1500, 1800, 2200})

    def test_dashboard_requires_pid_identity_and_recent_heartbeat(self):
        candidate = dict(pid=4, updated_at=1)
        process = dict(ProcessId=4, ParentProcessId=0, CommandLine="python -m history.stage3.run")
        self.assertFalse(activity(candidate, [process], {4: 200}, {4: 90})["running"])
        other = dict(process, CommandLine="python -m app")
        self.assertFalse(activity(candidate, [other], {4: 200}, {4: 90})["running"])


if __name__ == "__main__":
    unittest.main()
