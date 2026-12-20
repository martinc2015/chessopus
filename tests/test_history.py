from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import chess.pgn

from history.archive import digest, download
from history.importer import USER, ingest


def fixture(ident, color="white", rules="chess"):
    game = chess.pgn.Game()
    names = (
        {"white": USER, "black": "Rival"}
        if color == "white"
        else {"white": "Rival", "black": USER}
    )
    game.headers.update(
        {
            "White": names["white"],
            "Black": names["black"],
            "Result": "1-0",
            "Link": "https://www.chess.com/game/live/" + ident,
        }
    )
    node = game
    board = chess.Board()
    for uci in ("d2d4", "d7d5", "c2c4"):
        move = board.parse_uci(uci)
        node = node.add_variation(move)
        board.push(move)
    return {
        "uuid": ident,
        "url": game.headers["Link"],
        "rules": rules,
        "pgn": str(game),
        "rated": True,
        "end_time": 1570000000,
        "time_class": "rapid",
        "time_control": "600",
        "fen": board.fen(),
        **{
            c: {
                "username": v,
                "rating": 1400,
                "result": "win" if c == "white" else "resigned",
            }
            for c, v in names.items()
        },
    }


class ImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.base = f"https://api.chess.com/pub/player/{USER}/games/"
        self.months = {
            "2020/01": [fixture("a"), fixture("variant", rules="chess960")],
            "2026/12": [fixture("b", "black"), fixture("a")],
        }
        self.requests = []

    def fetch(self, url, headers):
        self.requests.append((url, headers))
        key = url.removeprefix(self.base)
        if key == "archives":
            return json.dumps(
                {"archives": [self.base + m for m in self.months]}
            ).encode(), None
        if key.endswith("/pgn"):
            data = "\n\n".join(
                g["pgn"] for g in reversed(self.months[key[:-4]])
            ).encode()
        else:
            data = json.dumps({"games": self.months[key]}).encode()
        etag = digest(data)
        return (None, None) if headers.get("If-None-Match") == etag else (data, etag)

    def sync(self):
        manifest = download(
            USER,
            self.root,
            now=datetime(2026, 12, 12, tzinfo=timezone.utc),
            request=self.fetch,
        )
        return ingest(self.db, self.root, manifest)

    def test_originals_dedup_colors_and_incremental_update(self):
        self.assertEqual(self.sync(), 2)
        expected = self.months["2020/01"][0]["pgn"]
        self.assertIn(expected.encode(), (self.root / "pgn/2020-01.pgn").read_bytes())
        self.assertEqual(
            self.db.execute("SELECT id,color,result FROM games ORDER BY id").fetchall(),
            [("a", "white", "win"), ("b", "black", "loss")],
        )
        self.assertEqual(
            self.db.execute(
                "SELECT uci FROM moves WHERE own=1 AND game_id='b'"
            ).fetchall(),
            [("d7d5",)],
        )
        self.requests.clear()
        self.assertEqual(self.sync(), 0)
        self.assertFalse(any("2020/01" in url for url, _ in self.requests))
        self.assertTrue(
            all("If-None-Match" in h for url, h in self.requests if "2026/12" in url)
        )
        self.months["2026/12"].append(fixture("c"))
        self.assertEqual(self.sync(), 1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM games").fetchone()[0], 3)
        self.months["2026/12"] = [fixture("c")]
        self.sync()
        self.assertEqual(
            self.db.execute("SELECT id FROM games ORDER BY id").fetchall(),
            [("a",), ("c",)],
        )

    def test_rollback_and_repair(self):
        self.sync()
        self.months["2026/12"].append(fixture("c"))
        self.months["2026/12"][-1]["fen"] = chess.STARTING_FEN
        with self.assertRaisesRegex(ValueError, "Posición final"):
            self.sync()
        self.assertEqual(self.db.execute("SELECT count(*) FROM games").fetchone()[0], 2)
        self.months["2026/12"][-1] = fixture("c")
        (self.root / "pgn/2020-01.pgn").write_bytes(b"incompleto")
        self.assertEqual(self.sync(), 1)
        self.assertTrue(
            (self.root / "pgn/2020-01.pgn").read_bytes().startswith(b"[Event")
        )

    def test_alias_in_original_pgn_and_unmatched_archive(self):
        self.months["2020/01"][0]["pgn"] = self.months["2020/01"][0]["pgn"].replace(
            '[White "nk_martin"]', '[White "old_name"]'
        )
        self.sync()
        self.assertEqual(
            self.db.execute("SELECT color FROM games WHERE id='a'").fetchone()[0],
            "white",
        )
        manifest = json.loads((self.root / "archives.json").read_bytes())
        path = self.root / "pgn/2020-01.pgn"
        path.write_bytes(b"")
        manifest["2020-01"]["pgn"]["sha256"] = digest(b"")
        with self.assertRaisesRegex(ValueError, "faltan partidas"):
            ingest(self.db, self.root, manifest)
