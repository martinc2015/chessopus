"""Pruebas de extremo a extremo con Chromium sin interfaz ni audio."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import chess
from playwright.sync_api import sync_playwright, expect
from werkzeug.serving import make_server

from app import create_app


class BrowserEngine:
    def choose_move(self, board):
        move = chess.Move.from_uci("e2e4" if board.turn else "e7e5")
        if move not in board.legal_moves:
            move = next(iter(board.legal_moves))
        return SimpleNamespace(move=move, as_dict=lambda: {"book": True})


class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = BrowserEngine()
        cls.app = create_app(cls.engine)
        cls.server = make_server("127.0.0.1", 0, cls.app, threaded=True)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(headless=True, args=["--mute-audio"])
        cls.addClassCleanup(cls.browser.close)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    def setUp(self):
        self.app.extensions["chess_game"].reset(user_color=chess.WHITE)
        self.page = self.browser.new_page(viewport={"width": 800, "height": 800})
        self.addCleanup(self.page.close)
        self.errors = []
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.goto(self.url)
        self.board = self.page.locator("#board")
        expect(self.board).to_have_attribute("data-movable", "w")

    def move(self, src, dst):
        for sq in (src, dst):
            bounds = self.page.locator(f'.square[data-square="{sq}"]').bounding_box()
            self.page.mouse.click(
                bounds["x"] + bounds["width"] / 2, bounds["y"] + bounds["height"] / 2
            )

    def test_both_colors_moves_reload_and_flip(self):
        with self.page.expect_response(
            lambda r: r.url.endswith("/api/game/move")
        ) as played:
            self.move("e2", "e4")
        self.assertEqual(played.value.json()["engine_move"]["color"], "black")
        self.page.locator("#user-color").select_option("black")
        self.page.get_by_role("button", name="Nueva partida").click()
        expect(self.board).to_have_attribute("data-movable", "b")
        self.assertEqual(self.page.evaluate("chessClone.board.orientation"), "black")
        with self.page.expect_response(
            lambda r: r.url.endswith("/api/game/move")
        ) as played:
            self.move("g8", "f6")
        self.assertEqual(played.value.json()["user_move"]["uci"], "g8f6")
        expect(self.board).to_have_attribute("data-movable", "b")
        state = self.page.evaluate("chessClone.game.state")
        self.assertEqual(state["last_move"]["color"], "white")
        self.page.reload()
        expect(self.board).to_have_attribute("data-movable", "b")
        self.assertEqual(self.page.evaluate("chessClone.game.state.fen"), state["fen"])
        expect(self.page.locator("#user-color")).to_have_value("black")
        self.page.get_by_role("button", name="Girar tablero").click()
        self.assertEqual(self.page.evaluate("chessClone.board.orientation"), "white")
        self.assertEqual(self.errors, [])

    def test_black_checkmates_on_mobile(self):
        self.app.extensions["chess_game"].reset(
            "6k1/r7/8/8/8/8/5PPP/6K1 b - - 0 1", user_color=chess.BLACK
        )
        self.page.set_viewport_size({"width": 360, "height": 640})
        self.page.reload()
        expect(self.board).to_have_attribute("data-movable", "b")
        self.move("a7", "a1")
        expect(self.page.locator("#status")).to_contain_text("Ganaste")
        expect(self.board).to_have_attribute("data-movable", "none")
        self.assertEqual(self.errors, [])

    def test_thinking_survives_reload_and_can_be_cancelled_by_reset(self):
        policy = patch.object(self.engine, "policy", {"positions": {}}, create=True)
        policy.start()
        self.addCleanup(policy.stop)
        self.page.add_init_script("Math.random = () => 0;")
        self.page.reload()
        with self.page.expect_response(lambda r: r.url.endswith("/api/game/move")) as played:
            self.move("e2", "e4")
        response = played.value.json()
        self.assertFalse(response["engine_move"]["search"]["book_move"])
        status = self.page.locator("#status")
        expect(status).to_have_text("Pensando...")
        expect(self.board).to_have_attribute("data-movable", "none")
        self.page.wait_for_function("sessionStorage.getItem('chessopus:pending-reply') !== null")
        pending = self.page.evaluate("JSON.parse(sessionStorage.getItem('chessopus:pending-reply'))")
        self.assertEqual(pending["uci"], response["engine_move"]["uci"])
        self.page.reload()
        expect(status).to_have_text("Pensando...")
        before_fen = self.page.evaluate("chessClone.board.getFen()")
        self.assertEqual(before_fen, pending["beforeFen"])
        expect(self.board).to_have_attribute("data-movable", "w")
        self.assertEqual(self.page.evaluate("chessClone.game.state.fen"), response["fen"])

        self.page.evaluate("void chessClone.game.newGame('black', null)")
        expect(status).to_have_text("Pensando...")
        self.page.wait_for_function("sessionStorage.getItem('chessopus:pending-reply') !== null")
        self.page.evaluate("void chessClone.game.newGame('white', null)")
        expect(self.board).to_have_attribute("data-movable", "w")
        self.page.wait_for_timeout(3100)
        self.assertEqual(self.page.evaluate("chessClone.game.state.fen"), chess.STARTING_FEN)
        self.assertEqual(self.errors, [])

    def test_known_opening_replies_have_no_artificial_delay(self):
        delays = self.page.evaluate("""async () => {
          const { planReply } = await import('/static/js/response-timing.js');
          const start = chessClone.game.state.fen;
          const replies = await Promise.all([true, false].map((known) => planReply({
            last_move: { uci: 'e2e4', color: 'white', search: { book: true, book_move: known } },
          }, start, 0)));
          return replies.map(reply => reply.deadline);
        }""")
        self.assertEqual(delays[0], 0)
        self.assertGreaterEqual(delays[1], 3000)

    def test_appearance_is_independent_and_persists(self):
        pieces = self.page.locator("#piece-style")
        palette = self.page.locator("#board-style")
        king = self.page.locator(".piece.bK")
        light = self.page.locator(".square.light").first
        expect(pieces).to_have_value("classic")
        expect(palette).to_have_value("brown")
        expect(light).to_have_css("background-color", "rgb(240, 217, 181)")
        before = self.page.evaluate("chessClone.game.state.fen")
        for style in ("chessnut", "fantasy", "spatial", "classic", "fantasy"):
            pieces.select_option(style)
            directory = "pieces" if style == "classic" else f"piece-themes/{style}"
            image = f"{self.url}/static/img/{directory}/bK.svg"
            expect(king).to_have_css("background-image", f'url("{image}")')
            self.assertTrue(self.page.request.get(image).ok)
            expect(palette).to_have_value("brown")
        for color, rgb in (("blue", "222, 227, 230"), ("green", "255, 255, 221"),
                           ("brown", "240, 217, 181"), ("purple", "234, 223, 237")):
            palette.select_option(color)
            expect(light).to_have_css("background-color", f"rgb({rgb})")
            expect(pieces).to_have_value("fantasy")
        self.assertEqual(self.page.evaluate("chessClone.game.state.fen"), before)
        self.page.reload()
        expect(pieces).to_have_value("fantasy")
        expect(palette).to_have_value("purple")
        expect(light).to_have_css("background-color", "rgb(234, 223, 237)")
        self.assertEqual(self.errors, [])

    def test_clock_layout_keeps_colors_with_the_board(self):
        white = self.page.locator('[data-clock-color="white"]')
        black = self.page.locator('[data-clock-color="black"]')
        flip = self.page.get_by_role("button", name="Girar tablero")
        for width, height, beside in ((1280, 820, True), (667, 375, True), (390, 844, False)):
            with self.subTest(width=width, height=height):
                self.page.set_viewport_size({"width": width, "height": height})
                board = self.board.bounding_box()
                for top, bottom in ((black, white), (white, black)):
                    top_box, bottom_box = top.bounding_box(), bottom.bounding_box()
                    bottom_edge = board["y"] + board["height"]
                    if beside:
                        self.assertGreater(top_box["x"], board["x"] + board["width"])
                        self.assertGreater(bottom_box["x"], board["x"] + board["width"])
                        self.assertAlmostEqual(top_box["y"], board["y"], delta=2)
                        self.assertAlmostEqual(bottom_box["y"] + bottom_box["height"], bottom_edge, delta=2)
                    else:
                        self.assertLess(top_box["y"] + top_box["height"], board["y"])
                        self.assertGreater(bottom_box["y"], bottom_edge)
                    flip.click()
                self.assertEqual(self.page.evaluate("document.documentElement.scrollWidth"), width)

    def test_timed_game_flags_both_sides_and_ignores_late_reply(self):
        now = [1000.0]
        unblock = threading.Event()
        started = threading.Event()
        finished = threading.Event()
        choose = self.engine.choose_move
        game = self.app.extensions["chess_game"]
        search = game._search

        def slow_engine(board):
            started.set()
            unblock.wait(15)
            return choose(board)

        def observe_search(*args):
            try:
                search(*args)
            finally:
                finished.set()

        white = self.page.locator('[data-clock-color="white"]')
        black = self.page.locator('[data-clock-color="black"]')
        selector = self.page.locator("#time-control")
        reset = self.page.get_by_role("button", name="Nueva partida")
        status = self.page.locator("#status")
        self.page.clock.install()
        with patch("game.timed.monotonic", side_effect=lambda: now[0]), \
             patch.object(self.engine, "choose_move", side_effect=slow_engine), \
             patch.object(game, "_search", side_effect=observe_search):
            try:
                reset.click()
                expect(white.locator("time")).to_have_text("5:00")
                expect(black.locator("time")).to_have_text("5:00")
                expect(white).to_have_class("chess-clock is-active")
                selector.select_option("10")
                self.assertEqual(game.state()["clock"]["minutes"], 5)
                now[0] += 300
                self.page.clock.fast_forward(300_000)
                expect(status).to_have_text("Perdiste por tiempo.")
                expect(white.locator("time")).to_have_text("0:00")
                expect(self.board).to_have_attribute("data-movable", "none")

                reset.click()
                expect(white.locator("time")).to_have_text("10:00")
                expect(self.board).to_have_attribute("data-movable", "w")
                self.move("e2", "e4")
                self.assertTrue(started.wait(2))
                expect(black).to_have_class("chess-clock is-active")
                now[0] += 599
                self.page.reload()
                expect(black.locator("time")).to_have_text("0:01")
                expect(white.locator("time")).to_have_text("10:00")
                expect(black).to_have_class("chess-clock is-active")
                before = game.state()["fen"]
                now[0] += 1
                self.page.clock.fast_forward(1000)
                expect(status).to_have_text("¡Ganaste por tiempo!")
                expect(black.locator("time")).to_have_text("0:00")
                expect(self.board).to_have_attribute("data-movable", "none")
                unblock.set()
                self.assertTrue(finished.wait(2))
                final = game.state()
                self.assertEqual((final["fen"], final["winner"], final["result"]), (before, "white", "1-0"))
                self.assertEqual(final["last_move"]["uci"], "e2e4")
                self.assertEqual(self.errors, [])
            finally:
                unblock.set()

    def _clock_seconds(self, locator):
        minutes, seconds = locator.locator("time").text_content().split(":")
        return int(minutes) * 60 + int(seconds)

    def _delay_move_response(self, ms):
        self.page.evaluate("""(ms) => {
          const bridge = chessClone.bridge;
          const original = bridge.sendMove.bind(bridge);
          bridge.sendMove = async (...args) => {
            const response = await original(...args);
            await new Promise((resolve) => setTimeout(resolve, ms));
            return response;
          };
        }""", ms)

    def test_clock_switches_to_engine_immediately_white(self):
        unblock, started = threading.Event(), threading.Event()
        choose = self.engine.choose_move

        def slow_engine(board):
            started.set()
            unblock.wait(15)
            return choose(board)

        white = self.page.locator('[data-clock-color="white"]')
        black = self.page.locator('[data-clock-color="black"]')
        try:
            with patch.object(self.engine, "choose_move", side_effect=slow_engine):
                self.page.get_by_role("button", name="Nueva partida").click()
                expect(self.board).to_have_attribute("data-movable", "w")
                self._delay_move_response(2500)
                self.move("e2", "e4")
                self.assertTrue(started.wait(2))
                # El motor ya está pensando y la respuesta no llegó: el reloj
                # del humano queda fijo y solo baja el del motor.
                expect(black).to_have_class("chess-clock is-active")
                expect(white).to_have_class("chess-clock")
                frozen_white = self._clock_seconds(white)
                before_black = self._clock_seconds(black)
                self.page.wait_for_timeout(1600)
                self.assertEqual(self._clock_seconds(white), frozen_white)
                self.assertLess(self._clock_seconds(black), before_black)
                self.page.wait_for_timeout(1500)
                self.assertLessEqual(abs(self._clock_seconds(white) - frozen_white), 1)
                unblock.set()
                expect(self.board).to_have_attribute("data-movable", "w")
                self.assertLessEqual(abs(self._clock_seconds(white) - frozen_white), 1)
                self.assertEqual(self.errors, [])
        finally:
            unblock.set()

    def test_clock_switches_to_engine_immediately_black(self):
        unblock, started = threading.Event(), threading.Event()
        blocking = [False]
        choose = self.engine.choose_move

        def slow_engine(board):
            if blocking[0]:
                started.set()
                unblock.wait(15)
            return choose(board)

        white = self.page.locator('[data-clock-color="white"]')
        black = self.page.locator('[data-clock-color="black"]')
        try:
            with patch.object(self.engine, "choose_move", side_effect=slow_engine):
                self.page.locator("#user-color").select_option("black")
                self.page.get_by_role("button", name="Nueva partida").click()
                expect(self.board).to_have_attribute("data-movable", "b")
                blocking[0] = True
                self._delay_move_response(2500)
                self.move("g8", "f6")
                self.assertTrue(started.wait(2))
                expect(white).to_have_class("chess-clock is-active")
                expect(black).to_have_class("chess-clock")
                frozen_black = self._clock_seconds(black)
                before_white = self._clock_seconds(white)
                self.page.wait_for_timeout(1600)
                self.assertEqual(self._clock_seconds(black), frozen_black)
                self.assertLess(self._clock_seconds(white), before_white)
                self.page.wait_for_timeout(1500)
                self.assertLessEqual(abs(self._clock_seconds(black) - frozen_black), 1)
                unblock.set()
                expect(self.board).to_have_attribute("data-movable", "b")
                self.assertLessEqual(abs(self._clock_seconds(black) - frozen_black), 1)
                self.assertEqual(self.errors, [])
        finally:
            unblock.set()

    def test_rejected_move_restores_official_clock(self):
        white = self.page.locator('[data-clock-color="white"]')
        black = self.page.locator('[data-clock-color="black"]')
        self.page.get_by_role("button", name="Nueva partida").click()
        expect(self.board).to_have_attribute("data-movable", "w")
        black_before = black.locator("time").text_content()
        self.page.evaluate("""async () => {
          const bridge = chessClone.bridge;
          bridge.sendMove = async () => {
            await new Promise((resolve) => setTimeout(resolve, 1500));
            const body = await bridge.getGame();
            throw Object.assign(new Error('rechazada'), { body });
          };
        }""")
        self.move("e2", "e4")
        # Mientras tanto el cambio optimista ya cambió el reloj al motor.
        self.assertTrue(self.page.evaluate(
            "document.querySelector('[data-clock-color=\"black\"]').classList.contains('is-active')"))
        expect(self.board).to_have_attribute("data-movable", "w")
        self.assertEqual(self.page.evaluate("chessClone.game.state.fen"), chess.STARTING_FEN)
        # Sin duplicar descuentos: las negras vuelven al tiempo oficial y el
        # reloj del humano vuelve a correr.
        expect(white).to_have_class("chess-clock is-active")
        expect(black).to_have_class("chess-clock")
        self.assertEqual(black.locator("time").text_content(), black_before)
        before_white = self._clock_seconds(white)
        self.page.wait_for_timeout(1200)
        self.assertLess(self._clock_seconds(white), before_white)
        self.assertEqual(self.errors, [])

    def test_position_categories_and_historical_ranges(self):
        results = self.page.evaluate("""async () => {
          const { Chess } = await import('/static/js/vendor/chess-1.4.0.js');
          const { classify, responseMs, RANGES } = await import('/static/js/response-timing.js');
          const { seconds } = await (await fetch('/static/js/response-timing-profile.json')).json();
          const cases = [
            [new Chess(), 'e2e4', {book:true}],
            [new Chess('7k/6Q1/8/5K2/8/8/8/8 b - - 0 1'), 'h8g7', {}],
            [new Chess(), 'e2e4', {}],
            [new Chess('r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 14'), 'e5g6', {}],
            [new Chess('1r4k1/P7/8/8/8/8/8/6K1 w - - 0 1'), 'a7a8q', {}],
          ];
          return cases.map(([position, uci, metadata]) => {
            const context = classify(position, uci, metadata);
            const { category } = context;
            const [low, high] = RANGES[category].map((s) => s * 1000);
            const draws = [0, .25, .75, 1].map((p) => responseMs(context, seconds[category], p));
            const shorter = responseMs({category, complexity: 0}, seconds[category], .5);
            const longer = responseMs({category, complexity: 1}, seconds[category], .5);
            return { category, variable: draws[1] < draws[2], within: draws.every((d) => d >= low && d <= high),
                     complexityMatters: shorter < longer };
          });
        }""")
        self.assertEqual([r["category"] for r in results], ["repertoire", "obvious", "normal", "tactical", "endgame"])
        self.assertTrue(all(r["within"] and r["variable"] and r["complexityMatters"] for r in results))
