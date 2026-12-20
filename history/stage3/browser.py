"""Control de calidad Chromium headless y sin audio."""

import argparse
import random
from statistics import median, quantiles
import threading
import time

import chess
from playwright.sync_api import expect, sync_playwright
from werkzeug.serving import make_server

from app import create_app
from engine.personal import PersonalDecision, PersonalEngine
from history.archive import digest, write_json
from . import MODELS, OUT
from .model import Candidate


class CandidatePlayer:
    def __init__(self, path):
        self.engine = Candidate.load(path)
        self.sha256 = digest(path.read_bytes())
        self.rng = random.Random(3189)

    def choose_move(self, board):
        start = time.perf_counter()
        moves, p, _ = self.engine.probabilities(board)
        if not moves:
            return PersonalDecision(None, 0, 0, 0)
        i = self.rng.choices(range(len(moves)), weights=p)[0]
        return PersonalDecision(moves[i], 0, float(p[i]), (time.perf_counter()-start)*1000)


def checker(page, base, app, shot, result):
    checks = result["checks"]
    board_div = page.locator("#board")
    game = app.extensions["chess_game"]

    def state():
        return page.request.get(base + "/api/game").json()

    def at(fen, white=True):
        game.reset(fen, user_color=white)
        page.goto(base, wait_until="domcontentloaded")
        expect(board_div).to_have_attribute("data-movable", "w" if white else "b")

    def play(src, dst, promotion=None):
        with page.expect_response(lambda r: r.url.endswith("/api/game/move")) as pending:
            for square in (src, dst):
                bounds = page.locator(f'.square[data-square="{square}"]').bounding_box()
                page.mouse.click(bounds["x"]+bounds["width"]/2, bounds["y"]+bounds["height"]/2)
            if promotion:
                page.locator(f".promotion-choice.w{promotion.upper()}").click()
        response = pending.value
        assert response.ok, response.text()
        data = response.json()
        page.wait_for_function("(fen) => window.chessClone.game.state?.fen === fen", arg=data["fen"])
        assert data["user_move"]["uci"] == src + dst + (promotion or "")
        return data

    at("4k3/pp6/8/8/8/8/PP6/4K2R w K - 0 1")
    after = play("e1", "g1")
    position = chess.Board(after["fen"])
    assert position.piece_at(chess.F1) == chess.Piece.from_symbol("R")
    assert position.king(chess.WHITE) == chess.G1
    checks["castling"] = after["fen"]
    page.screenshot(path=str(shot / "01-enroque.png"))

    at("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
    position = chess.Board(play("e5", "d6")["fen"])
    assert position.piece_at(chess.D5) is None and position.piece_at(chess.D6) == chess.Piece.from_symbol("P")
    checks["en_passant"] = position.fen()

    at("7k/Pp6/8/8/8/8/8/7K w - - 0 1")
    position = chess.Board(play("a7", "a8", "r")["fen"])
    assert position.piece_at(chess.A8) == chess.Piece.from_symbol("R")
    checks["underpromotion"] = position.fen()
    page.screenshot(path=str(shot / "02-subpromocion.png"))

    page.set_viewport_size({"width": 360, "height": 640})
    at("6k1/r7/8/8/8/8/5PPP/6K1 b - - 0 1", white=False)
    checkmate = play("a7", "a1")
    expect(page.locator("#status")).to_contain_text("Ganaste")
    assert checkmate["status"] == "checkmate" and checkmate["result"] == "0-1"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    checks["mobile_mate"] = checkmate["fen"]
    page.screenshot(path=str(shot / "03-mate-movil.png"))

    # Dos caballos de colores opuestos permiten una construcción de mate.
    # Capturar el caballo negro deja solo rey y caballo frente al rey.
    at("7k/8/8/8/8/8/1n6/K5N1 w - - 0 1")
    draw = play("a1", "b2")
    expect(page.locator("#status")).to_contain_text("material insuficiente")
    assert draw["result"] == "1/2-1/2" and draw["engine_move"] is None
    checks["draw"] = draw["fen"]

    select = page.get_by_role("combobox")
    select.select_option("black")
    page.get_by_role("button", name="Nueva partida").click()
    expect(board_div).to_have_attribute("data-movable", "b")
    assert page.evaluate("chessClone.board.orientation") == "black"
    checks["reset_black"] = state()["fen"]
    page.get_by_role("button", name="Girar tablero").click()
    assert page.evaluate("chessClone.board.orientation") == "white"
    checks["flip"] = True

    before = state()
    response = page.request.post(base + "/api/game/move",
        data=dict(uci="a8a1", fen=before["fen"]))
    assert response.status == 400 and response.json()["fen"] == before["fen"]
    checks["illegal_unchanged"] = True

    latency = []
    for user in ("white", "black"):
        rng = random.Random(310 if user == "white" else 311)
        initial = page.request.post(base + "/api/game/reset", data={"color": user}).json()
        position = chess.Board(initial["fen"])
        if user == "black":
            position = chess.Board()
            position.push_uci(initial["last_move"]["uci"])
        final = initial
        for _ in range(160):
            if final["game_over"]:
                break
            assert final["legal_moves"] and len(final["legal_moves"]) == len(list(position.legal_moves))
            action = rng.choice(sorted(final["legal_moves"]))
            now = time.perf_counter()
            response = page.request.post(base + "/api/game/move", data=dict(uci=action, fen=final["fen"]))
            assert response.ok, response.text()
            final = response.json()
            latency.append((time.perf_counter()-now)*1000)
            position.push_uci(final["user_move"]["uci"])
            if final["engine_move"]:
                position.push_uci(final["engine_move"]["uci"])
            assert position.fen() == final["fen"]
        assert final["game_over"], f"La partida con {user} superó el límite de la prueba"
        page.reload()
        expect(board_div).to_have_attribute("data-movable", "none")
        checks[f"full_game_{user}"] = dict(plies=len(position.move_stack), result=final["result"],
            termination=final["termination"], uci=" ".join(m.uci() for m in position.move_stack))
        page.screenshot(path=str(shot / f"04-partida-{user}.png"))
    checks["http_latency"] = dict(n=len(latency), median_ms=median(latency),
                                   p95_ms=quantiles(latency, n=20)[18], max_ms=max(latency))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=type(OUT), default=MODELS["stage2"])
    parser.add_argument("--app", default="http://127.0.0.1:5000")
    parser.add_argument("--dashboard", default="http://127.0.0.1:5001")
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    player = CandidatePlayer(args.model) if args.candidate else PersonalEngine(args.model, seed=3189)
    destination = OUT / "candidate-browser" / args.model.stem if args.candidate else OUT
    shots = destination / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    app = create_app(player)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    report = dict(model_sha256=player.sha256, errors=[], checks={})
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=["--mute-audio"])
            report["chromium"] = browser.version
            page = browser.new_page(viewport={"width": 1060, "height": 850})
            page.on("pageerror", lambda e: report["errors"].append(str(e)))
            page.on("console", lambda m: report["errors"].append(m.text) if m.type == "error" else None)
            api = page.request.get(args.app + "/api/clone").json()
            assert api["model_sha256"] == digest(MODELS["stage2"].read_bytes())
            report["checks"]["live_backend"] = api
            base = f"http://127.0.0.1:{server.server_port}"
            assert page.request.get(base + "/api/clone").json()["model_sha256"] == player.sha256
            checker(page, base, app, shots, report)
            page.set_viewport_size({"width": 1120, "height": 900})
            page.goto(args.dashboard)
            expect(page.get_by_role("heading", name="Etapa 3", exact=True)).to_be_visible()
            initial_status = page.request.get(args.dashboard + "/api/stage3").json()
            with page.expect_response(lambda r: r.url.endswith("/api/stage3"), timeout=8000):
                pass
            page.screenshot(path=str(shots / "05-dashboard.png"), full_page=True)
            page.set_viewport_size({"width": 390, "height": 800})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.screenshot(path=str(shots / "06-dashboard-movil.png"), full_page=True)
            page.get_by_role("link", name="Historial · Etapas 1 y 2").click()
            assert page.url.endswith("/stage2") and page.request.get(args.dashboard + "/api/status").ok
            report["checks"]["dashboard"] = dict(phase=initial_status["phase"], shots=len(initial_status["shots"]))
            browser.close()
        if report["errors"]:
            raise AssertionError(report["errors"])
    except BaseException as exc:
        report["failure"] = repr(exc)
        raise
    finally:
        server.shutdown()
        server.server_close()
        write_json(destination / "playwright-report.json", report)


if __name__ == "__main__":
    main()
