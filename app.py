"""Chess Clone — servidor web.

Este módulo es solo la capa HTTP: sirve la interfaz y traduce peticiones
JSON a llamadas sobre la partida. Las responsabilidades están separadas:

  - game/    estado de la partida y reglas (python-chess)
  - engine/  política personal de elección de jugadas
  - app.py   API de comunicación con el frontend
"""

from flask import Blueprint, Flask, current_app, jsonify, render_template, request

from engine import Engine
from engine.personal import PersonalEngine
from engine.queen_endgame import load_weights as load_queen_endgame
from game import START_FEN, MoveError
from game.timed import TIME_CONTROLS, TimedGame

from build_version import load as load_build

BUILD = load_build("5.1.7")
APP_VERSION = BUILD["version"]

api = Blueprint("api", __name__, url_prefix="/api")


def _game() -> TimedGame:
    return current_app.extensions["chess_game"]


@api.get("/health")
def health():
    """Comprueba que el backend está en funcionamiento."""
    return jsonify(status="ok")


@api.get("/board/position")
def board_position():
    """Devuelve la posición inicial estándar en formato FEN."""
    return jsonify(fen=START_FEN)


@api.get("/clone")
def clone_info():
    """Identifica esta aplicación para los lanzadores locales."""
    return jsonify(application="ChessOpus", version=APP_VERSION, build=BUILD, endgame_profile="queen-endgame-v1" if load_queen_endgame() is not None else None, player="nk_martin", model_sha256=current_app.extensions["model_sha256"], **current_app.extensions["chessopus_training"])


@api.get("/game")
def get_game():
    """Estado actual de la partida."""
    return jsonify(_game().state())


@api.post("/game/move")
def play_move():
    """Recibe la jugada del usuario (UCI) y devuelve el estado de la partida.

    Cuerpo: {"uci": "e2e4", "fen": "<posición sobre la que se jugó>"}
    El campo "fen" es opcional; si se envía, evita aplicar jugadas duplicadas.
    """
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return _error(MoveError("bad_request", "Se esperaba un objeto JSON."))
    uci = data.get("uci")
    fen = data.get("fen")
    game_id = data.get("game_id")
    if (not isinstance(uci, str) or (fen is not None and not isinstance(fen, str))
            or (game_id is not None and type(game_id) is not int)):
        return _error(MoveError("bad_request", 'Se esperaba {"uci": "e2e4", "fen": "..."}.'))
    try:
        return jsonify(_game().play(uci.strip(), expected_fen=fen, game_id=game_id))
    except MoveError as err:
        return _error(err)


@api.post("/game/reset")
def reset_game():
    """Empieza una partida nueva desde la posición inicial."""
    data = request.get_json(silent=True) if request.data else {}
    if not isinstance(data, dict) or data.get("color") not in (None, "white", "black"):
        return _error(MoveError("bad_request", "El color debe ser white o black."))
    color = data.get("color")
    minutes = data.get("minutes")
    if minutes is not None and (type(minutes) is not int or minutes not in TIME_CONTROLS):
        return _error(MoveError("bad_request", "Elegí 5 o 10 minutos por jugador."))
    return jsonify(_game().reset(user_color=None if color is None else color == "white", minutes=minutes))


def _error(err: MoveError):
    """Respuesta de error con el estado actual, para que el cliente se resincronice."""
    return jsonify(error=err.code, message=err.message, **_game().state()), err.status


def create_app(engine: Engine | PersonalEngine | None = None) -> Flask:
    """La partida utiliza el modelo entrenado con el historial personal."""
    app = Flask(__name__)
    engine = engine or PersonalEngine()
    app.extensions["chess_game"] = TimedGame(engine)
    app.extensions["model_sha256"] = getattr(engine, "sha256", None)
    app.extensions["chessopus_training"] = {
        key: getattr(engine, key, None)
        for key in ("style_adjustment", "style_adjustment_4h", "style_adjustment_6h", "style_adjustment_6h05", "style_adjustment_6h15")
    }
    app.register_blueprint(api)

    @app.get("/")
    def index():
        return render_template("index.html", build=BUILD)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
