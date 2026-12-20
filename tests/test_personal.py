import json
import sqlite3
import unittest

import chess
import numpy as np

from engine.personal import PersonalEngine, position_key
from engine.style_features import FEATURES, candidates, tactical_values
from history.fit import repertoire
from history.importer import ROOT


class PersonalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clone = PersonalEngine(seed=9)

    def test_splits_and_exact_personal_counts(self):
        with sqlite3.connect(ROOT / "history.sqlite3") as db:
            folder = ROOT / "style-v2/recent" if "recent_book" in self.clone.policy else ROOT
            splits = json.loads((folder / "splits.json").read_text())
            for key in splits:
                for other in splits:
                    if key != other:
                        self.assertTrue(set(splits[key]).isdisjoint(splits[other]))
            book = repertoire(db, splits["train"])
            self.assertEqual(self.clone.policy["positions"], book)
            for ids in splits.values():
                self.assertTrue(ids)
            ordered = [
                db.execute("SELECT end_time FROM games WHERE id=?", (i,)).fetchone()[0]
                for group in ("train", "calibration", "validation")
                for i in splits[group]
            ]
            self.assertEqual(ordered, sorted(ordered))

    def test_empirical_frequencies_both_colors(self):
        for start in ([], ["e2e4"]):
            board = chess.Board()
            for move in start:
                board.push_uci(move)
            moves, p, book = self.clone.probabilities(board)
            self.assertTrue(book)
            book_counts = self.clone.policy.get("recent_book", self.clone.policy["positions"])
            counts = book_counts[position_key(board.fen())]
            self.assertGreater(len(counts), 1)
            np.testing.assert_allclose(
                p, [counts.get(m.uci(), 0) / sum(counts.values()) for m in moves]
            )
            observed = {self.clone.choose_move(board).move.uci() for _ in range(150)}
            self.assertGreater(len(observed), 1)
            self.assertTrue(observed.issubset(counts))

    def test_unseen_position_and_terminal(self):
        board = chess.Board("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1")
        fen = board.fen()
        self.assertNotIn(position_key(fen), self.clone.policy["positions"])
        moves, p, book = self.clone.probabilities(board)
        self.assertFalse(book)
        self.assertEqual(set(moves), set(board.legal_moves))
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertGreater(max(p) - min(p), 0.01)
        self.assertEqual(board.fen(), fen)
        self.assertEqual(board.move_stack, [])
        board = chess.Board("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1")
        self.assertIsNone(self.clone.choose_move(board).move)

    def test_features_special_moves_restore_board(self):
        for fen in (
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "k7/8/8/3pP3/8/8/8/7K w - d6 0 1",
            "8/P6k/8/8/8/8/8/K7 w - - 0 1",
        ):
            board = chess.Board(fen)
            moves = list(board.legal_moves)
            rows = candidates(board, moves)
            self.assertTrue(all(len(row) == len(FEATURES) for row in rows))
            self.assertEqual(len(tactical_values(board, moves)), len(moves))
            self.assertEqual(board.fen(), fen)
            self.assertFalse(board.move_stack)
