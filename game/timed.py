"""Partidas locales con reloj monotónico y respuestas del motor en segundo plano."""

import logging
from math import ceil
from threading import Lock, RLock, Thread
from time import monotonic, sleep

import chess

from .reply_timing import reply_metadata, reply_seconds
from .state import START_FEN, Game, MoveError, _color_name, game_outcome


TIME_CONTROLS = (5, 10)


class TimedGame(Game):
    def __init__(self, engine):
        super().__init__(engine)
        self._lock = RLock()
        self._search_lock = Lock()
        self._game_id = 0
        self._clock = None

    def reset(self, fen=START_FEN, user_color=None, minutes=None):
        with self._lock:
            if minutes is None:
                previous = self._clock
                self._clock = None
                try:
                    state = super().reset(fen, user_color)
                except Exception:
                    self._clock = previous
                    raise
                self._game_id += 1
                return state

            if type(minutes) is not int or minutes not in TIME_CONTROLS:
                raise ValueError("Elegí 5 o 10 minutos por jugador")
            self._board = chess.Board(fen)
            if user_color is not None:
                self._user_color = user_color
            self._last_move = None
            self._game_id += 1
            self._clock = {
                "minutes": minutes,
                "remaining": {chess.WHITE: minutes * 60, chess.BLACK: minutes * 60},
                "started": monotonic() if game_outcome(self._board) is None else None,
                "flagged": None,
                "engine_error": False,
            }
            self._start_search()
            return self._snapshot()

    def play(self, uci, expected_fen=None, game_id=None):
        with self._lock:
            if game_id is not None and (self._clock is None or game_id != self._game_id):
                raise MoveError("game_changed", "La partida ya cambió.", 409)
            if self._clock is None:
                return super().play(uci, expected_fen)

            now = monotonic()
            self._expire(now)
            board = self._board
            if self._clock["started"] is None:
                raise MoveError("game_over", "La partida ya terminó.", 409)
            if expected_fen is not None and expected_fen != board.fen():
                raise MoveError("position_mismatch", "La posición ya cambió.", 409)
            if board.turn != self._user_color:
                raise MoveError("not_your_turn", "No es tu turno.", 409)
            try:
                move = chess.Move.from_uci(uci)
            except (TypeError, ValueError):
                raise MoveError("invalid_move", f"Jugada con formato no válido: {uci!r}.") from None
            if not board.is_legal(move):
                raise MoveError("illegal_move", f"Jugada ilegal: {uci}.")

            user_move = self._play_timed(move, now)
            self._start_search()
            return {**self._snapshot(), "user_move": user_move, "engine_move": None}

    def _reply(self):
        fen = self._board.fen()
        with self._search_lock:
            reply = super()._reply()
        metadata = reply_metadata(self._engine, fen, reply["uci"], reply["search"])
        self._last_move["search"] = reply["search"] = metadata
        return reply

    def _start_search(self):
        started = self._clock["started"]
        if started is not None and self._board.turn != self._user_color:
            expires = started + self._clock["remaining"][self._board.turn]
            args = self._game_id, self._board.copy(), started, expires
            Thread(target=self._search, args=args, daemon=True).start()

    def _search(self, game_id, position, started, expires):
        try:
            with self._search_lock:
                if game_id != self._game_id:
                    return
                result = self._engine.choose_move(position)
            if result.move is None or not position.is_legal(result.move):
                raise ValueError("El motor devolvió una jugada ilegal")
            metadata = reply_metadata(self._engine, position.fen(), result.move.uci(), result.as_dict())
            reveal_at = min(expires, started + reply_seconds(position, result.move, metadata))
            wait = reveal_at - monotonic()
            if wait > 0 and game_id == self._game_id:
                sleep(wait)
        except Exception:
            logging.exception("Error al calcular una jugada con reloj")
            result = None

        with self._lock:
            if game_id != self._game_id:
                return
            now = monotonic()
            self._expire(now)
            if self._clock["started"] is None:
                return
            if result is None:
                self._charge(now)
                self._clock.update(started=None, engine_error=True)
                return
            self._play_timed(result.move, now)
            self._last_move["search"] = metadata

    def _remaining(self, color, now):
        started = self._clock["started"]
        elapsed = now - started if started is not None and self._board.turn == color else 0
        return max(0, self._clock["remaining"][color] - elapsed)

    def _charge(self, now):
        color = self._board.turn
        self._clock["remaining"][color] = self._remaining(color, now)

    def _expire(self, now):
        color = self._board.turn
        if self._clock["started"] is not None and self._remaining(color, now) == 0:
            self._clock["remaining"][color] = 0
            self._clock.update(started=None, flagged=color)

    def _play_timed(self, move, now):
        self._charge(now)
        info = self._push(move)
        self._clock["started"] = now if game_outcome(self._board) is None else None
        return info

    def _snapshot(self):
        if self._clock is None:
            return super()._snapshot()

        now = monotonic()
        self._expire(now)
        state = super()._snapshot()
        flagged = self._clock["flagged"]
        if flagged is not None:
            state.update(status="timeout", termination="timeout", game_over=True, legal_moves=[],
                         winner=_color_name(not flagged), result="0-1" if flagged else "1-0")
        elif self._clock["engine_error"]:
            state.update(status="engine_error", termination="engine_error", game_over=True, legal_moves=[])

        return {**state, "clock": {
            "game_id": self._game_id,
            "minutes": self._clock["minutes"],
            "active": state["turn"] if self._clock["started"] is not None else None,
            "white_ms": ceil(self._remaining(chess.WHITE, now) * 1000),
            "black_ms": ceil(self._remaining(chess.BLACK, now) * 1000),
        }}
