import os
import unittest

import chess
import chess.engine

from engine.queen_endgame import _non_draw_moves, closing_move, eligible, load_weights

SCREEN = "6k1/5p1p/p5p1/qb1p3P/3P1P2/4P3/2K5/8 b - - 0 1"
POSITIONS = (
    SCREEN,
    "8/8/8/3k4/8/2K5/3B4/2Q5 w - - 0 1",
    "8/8/8/4k3/8/3K4/3Q4/8 w - - 0 1",
    "8/5p2/7k/8/3Q4/2K5/2B5/8 w - - 0 1",
)


class QueenEndgameTest(unittest.TestCase):
    def test_unrelated_positions_unchanged(self):
        def forbidden():
            raise AssertionError("unrelated position invoked the endgame probe")
        self.assertFalse(eligible(chess.Board()))
        self.assertIsNone(closing_move(chess.Board(), probe=forbidden))
        self.assertIsNone(closing_move(chess.Board("7k/6q1/8/8/8/8/1Q6/K7 w - - 0 1"), probe=forbidden))

    def test_immediate_mate(self):
        self.assertIsNotNone(load_weights())
        b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        original = b.fen()
        m = closing_move(b, probe=object())
        self.assertEqual(b.fen(), original)
        b.push(m)
        self.assertTrue(b.is_checkmate())

    def test_does_not_offer_repetition(self):
        b = chess.Board("7k/8/8/8/8/2Q5/8/K7 b - - 0 1")
        for move in ("h8h7", "c3b3", "h7h8", "b3c3", "h8h7", "c3b3", "h7h8"):
            b.push_uci(move)
        repeat = chess.Move.from_uci("b3c3")
        self.assertIn(repeat, b.legal_moves)
        original = b.fen()
        won, fresh, safe = _non_draw_moves(b, list(b.legal_moves))
        self.assertTrue(safe)
        self.assertNotIn(repeat, safe)
        self.assertEqual(b.fen(), original)
        self.assertEqual(len(b.move_stack), 7)

    @unittest.skipUnless(os.environ.get("CHESSOPUS_STOCKFISH"), "needs Stockfish 19")
    def test_four_winning_endgames_finish(self):
        from engine.personal import PersonalEngine
        bot = PersonalEngine(seed=7)
        with chess.engine.SimpleEngine.popen_uci(os.environ["CHESSOPUS_STOCKFISH"]) as defender:
            defender.configure({"Threads": 1, "Hash": 16})
            for fen in POSITIONS:
                with self.subTest(fen=fen):
                    b = chess.Board(fen)
                    side = b.turn
                    for _ in range(60):
                        if b.is_game_over(claim_draw=True):
                            break
                        m = bot.choose_move(b).move if b.turn == side else defender.play(
                            b, chess.engine.Limit(nodes=10000), game=fen
                        ).move
                        self.assertIn(m, b.legal_moves)
                        b.push(m)
                    outcome = b.outcome(claim_draw=True)
                    self.assertTrue(outcome and outcome.termination == chess.Termination.CHECKMATE)
                    self.assertEqual(outcome.winner, side)
                    if fen == SCREEN:
                        self.assertLessEqual(len(b.move_stack), 30)
