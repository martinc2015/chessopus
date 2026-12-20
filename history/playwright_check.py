"""Prueba Playwright headless de la aplicacion real con el modelo final.

Levanta la app en un puerto efimero, juega como blancas y como negras en
Chromium headless sin audio, guarda capturas y el reporte de la API.
"""

import json
import os
import threading

from pathlib import Path

import chess
from playwright.sync_api import expect, sync_playwright
from werkzeug.serving import make_server

from app import create_app
from engine.personal import PersonalEngine
from .archive import write_json
from .cycles import OUT
from .simulate import MODELS


def main():
    audit_dir = Path(os.environ.get("CHESSOPUS_AUDIT_DIR", OUT))
    shots = audit_dir / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    engine = PersonalEngine(
        os.environ.get("CHESSOPUS_MODEL_PATH") or str(MODELS["final"]), seed=123
    )
    app = create_app(engine)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    report = dict(url=url, model_sha256=engine.sha256, errors=[], api={})
    try:
        import urllib.request

        report["api"]["clone"] = json.loads(
            urllib.request.urlopen(url + "/api/clone").read()
        )
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=["--mute-audio"])
            page = browser.new_page(viewport={"width": 1000, "height": 900})
            page.on("pageerror", lambda e: report["errors"].append(str(e)))
            page.on("console", lambda m: report["errors"].append(m.text) if m.type == "error" else None)
            page.goto(url)
            page.wait_for_selector("#board")
            page.screenshot(path=str(shots / "01-inicial.png"))

            def click_square(sq):
                box = page.locator(f'.square[data-square="{sq}"]').bounding_box()
                page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)

            # Como blancas: 1.e4 y respuesta del clon
            with page.expect_response(lambda r: r.url.endswith("/api/game/move")) as played:
                click_square("e2")
                click_square("e4")
            state = played.value.json()
            report["api"]["after_e4"] = {
                "user": state.get("user_move"), "engine": state.get("engine_move"),
                "fen": state.get("fen"),
            }
            page.wait_for_timeout(300)
            page.screenshot(path=str(shots / "02-tras-e4.png"))

            # Otra jugada (la que siga el clon ahora con blancas ya movio; jugamos d2d4 si legal)
            # Como negras: nueva partida y respuesta de apertura del clon
            page.get_by_role("combobox").select_option("black")
            page.get_by_role("button", name="Nueva partida").click()
            page.wait_for_timeout(800)
            page.screenshot(path=str(shots / "03-como-negras.png"))
            with page.expect_response(lambda r: r.url.endswith("/api/game/move")) as played2:
                click_square("g8")
                click_square("f6")
            state2 = played2.value.json()
            report["api"]["as_black_after_nf6"] = {
                "user": state2.get("user_move"), "engine": state2.get("engine_move"),
                "fen": state2.get("fen"),
            }
            page.wait_for_timeout(300)
            page.screenshot(path=str(shots / "04-negras-nf6.png"))

            # Girar tablero y vista movil
            page.get_by_role("button", name="Girar tablero").click()
            page.screenshot(path=str(shots / "05-girado.png"))
            page.set_viewport_size({"width": 390, "height": 760})
            page.wait_for_timeout(300)
            page.screenshot(path=str(shots / "06-movil.png"))
            report["orientation"] = page.evaluate("chessClone.board.orientation")
            report["fen_final"] = page.evaluate("chessClone.game.state.fen")
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    write_json(audit_dir / "playwright-report.json", report)
    print(json.dumps(report, indent=1)[:2500], flush=True)
    if report["errors"]:
        raise SystemExit(f"Errores de pagina: {report['errors']}")


if __name__ == "__main__":
    main()
