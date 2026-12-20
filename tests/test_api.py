"""API HTTP (app.py)."""

import time
import unittest
from types import SimpleNamespace

import chess

from app import create_app
from engine import Engine
from engine.personal import position_key
from game import START_FEN
from game.reply_timing import reply_metadata, reply_seconds


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(Engine(seed=0)).test_client()

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok"})

    def test_board_position(self):
        self.assertEqual(self.client.get("/api/board/position").get_json(), {"fen": START_FEN})

    def test_get_game(self):
        state = self.client.get("/api/game").get_json()
        self.assertEqual(state["fen"], START_FEN)
        self.assertEqual(state["turn"], "white")
        self.assertEqual(state["status"], "in_progress")

    def test_move_returns_both_moves_and_new_state(self):
        started = time.perf_counter()
        response = self.client.post("/api/game/move", json={"uci": "e2e4", "fen": START_FEN})
        elapsed = time.perf_counter() - started
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["user_move"], {"uci": "e2e4", "san": "e4", "color": "white"})
        self.assertEqual(data["engine_move"]["color"], "black")
        for key in ("uci", "san", "search"):
            self.assertIn(key, data["engine_move"])
        for key in ("fen", "turn", "status", "check", "game_over", "result", "legal_moves", "last_move"):
            self.assertIn(key, data)
        self.assertEqual(data["turn"], "white")
        self.assertEqual(data["last_move"]["uci"], data["engine_move"]["uci"])
        self.assertLess(elapsed, 1.0)

    def test_illegal_move_returns_400_with_state(self):
        response = self.client.post("/api/game/move", json={"uci": "e2e5"})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data["error"], "illegal_move")
        self.assertEqual(data["fen"], START_FEN)

    def test_duplicate_submission_returns_409(self):
        self.client.post("/api/game/move", json={"uci": "e2e4", "fen": START_FEN})
        response = self.client.post("/api/game/move", json={"uci": "e2e4", "fen": START_FEN})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.get_json()["error"], "position_mismatch")

    def test_bad_request(self):
        self.assertEqual(self.client.post("/api/game/move", data="no-json").status_code, 400)
        self.assertEqual(self.client.post("/api/game/move", json={"uci": 42}).status_code, 400)

    def test_reset(self):
        self.client.post("/api/game/move", json={"uci": "d2d4"})
        state = self.client.post("/api/game/reset").get_json()
        self.assertEqual(state["fen"], START_FEN)
        self.assertIsNone(state["last_move"])
        self.assertEqual(self.client.get("/api/game").get_json(), state)

    def test_opening_timing_requires_the_exact_position_and_reply(self):
        position = chess.Board()
        position.push_san("e4")
        engine = SimpleNamespace(policy={"positions": {position_key(position.fen()): {"c7c5": 3}}})
        for variant, reply, known in (("e4", "c7c5", True), ("e4", "e7e5", False), ("d4", "c7c5", False)):
            with self.subTest(variant=variant, reply=reply):
                board = chess.Board()
                board.push_san(variant)
                metadata = reply_metadata(engine, board.fen(), reply, {"book": True})
                self.assertEqual(metadata["book_move"], known)
                seconds = reply_seconds(board, chess.Move.from_uci(reply), metadata)
                if known:
                    self.assertEqual(seconds, 0)
                else:
                    self.assertGreaterEqual(seconds, 3)


class DefaultEngineTests(unittest.TestCase):
    def test_personal_repertoire_replies_to_e4(self):
        client = create_app().test_client()
        data = client.post("/api/game/move", json={"uci": "e2e4", "fen": START_FEN}).get_json()
        self.assertTrue(data["engine_move"]["search"]["book"])
        self.assertEqual(data["engine_move"]["color"], "black")

    def test_black_user_gets_opening_and_can_reply(self):
        client = create_app().test_client()
        state = client.post("/api/game/reset",json={"color":"black"}).get_json()
        self.assertEqual((state["turn"],state["user_color"],state["last_move"]["color"]),("black","black","white"))
        data = client.post("/api/game/move",json={"uci":state["legal_moves"][0],"fen":state["fen"]}).get_json()
        self.assertEqual(data["engine_move"]["color"],"white")
        self.assertEqual(client.post("/api/game/reset").get_json()["user_color"],"black")
        self.assertEqual(client.post("/api/game/reset",json={"color":"verde"}).status_code,400)


if __name__ == "__main__":
    unittest.main()
