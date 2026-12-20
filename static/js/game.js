/**
 * game.js — Flujo de la partida en el navegador.
 *
 * Conecta el tablero con el backend: habilita solo las jugadas legales de
 * su color, envía cada jugada del usuario, bloquea el tablero mientras la
 * computadora piensa, ejecuta su respuesta y muestra el estado.
 * No decide nada sobre las reglas: todo lo valida el backend.
 */

import { START_FEN } from './board.js';
import { planReply } from './response-timing.js';

const DRAW_MESSAGES = {
  stalemate: 'Tablas por ahogado.',
  insufficient_material: 'Tablas por material insuficiente.',
  threefold_repetition: 'Tablas por triple repetición.',
  fivefold_repetition: 'Tablas por quíntuple repetición.',
  fifty_moves: 'Tablas por la regla de los 50 movimientos.',
  seventyfive_moves: 'Tablas por la regla de los 75 movimientos.',
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const THINKING = 'Pensando...';
const PENDING_REPLY = 'chessopus:pending-reply';

function storedReply(state) {
  try {
    const reply = JSON.parse(sessionStorage.getItem(PENDING_REPLY));
    if (reply?.finalFen === state.fen && reply.uci === state.last_move?.uci) return reply;
  } catch { /* La partida también funciona si el navegador bloquea el almacenamiento. */ }
  return null;
}

function storeReply(reply) {
  try {
    if (reply) sessionStorage.setItem(PENDING_REPLY, JSON.stringify(reply));
    else sessionStorage.removeItem(PENDING_REPLY);
  } catch { /* El almacenamiento solo sirve para continuar la pausa tras recargar. */ }
}

export class GameController {
  /**
   * @param {{ board: import('./board.js').ChessBoard,
   *           bridge: import('./engine-bridge.js').EngineBridge,
   *           statusEl: HTMLElement }} deps
   */
  constructor({ board, bridge, statusEl, clockEl }) {
    this.board = board;
    this.bridge = bridge;
    this.statusEl = statusEl;
    this.statusTextEl = statusEl.querySelector('.status-text') ?? statusEl;
    this.state = null;
    this.busy = false;     // hay una jugada en curso (la computadora está pensando)
    this.generation = 0;   // cambia con cada partida nueva: descarta respuestas viejas
    this.clockFaces = Array.from(clockEl.querySelectorAll('[data-clock-color]'), (face) => ({
      color: face.dataset.clockColor, face, time: face.querySelector('time'),
    }));
    this.clockAt = 0;
    this.optimisticClock = null;  // cambio de reloj hecho al jugar, pendiente del servidor
    this.pollAfter = 0;
    setInterval(() => this._paintClocks(), 100);
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) this._refreshTimed();
    });

    this.board.on('move', (move) => {
      if (move.source === 'user') this._onUserMove(move);
    });
  }

  /** Carga la partida que tenga el servidor (si se recarga la página, continúa). */
  async start() {
    await this._load(() => this.bridge.getGame(), true);
  }

  /** Empieza una partida nueva con el color elegido abajo. */
  async newGame(color = this.state?.user_color ?? 'white', minutes = 5) {
    this.generation += 1;
    this.optimisticClock = null;
    this.busy = true;
    const generation = this.generation;
    storeReply(null);
    try {
      await this._load(() => this.bridge.resetGame(color, minutes), true, color === 'black');
    } finally {
      if (generation === this.generation) this.busy = false;
    }
  }

  async _load(request, orient = false, opening = false) {
    const generation = this.generation;
    const startedAt = Date.now();
    this._lock(opening ? THINKING : 'Cargando…', 'thinking');
    try {
      const state = await request();
      if (generation === this.generation) {
        if (orient) this.board.setOrientation(state.user_color);
        const reply = state.clock ? null : opening && state.last_move
          ? await planReply(state, START_FEN, startedAt)
          : storedReply(state);
        await this._reveal(state, generation, reply);
      }
    } catch (err) {
      if (generation === this.generation) this._showError(err);
    }
  }

  async _onUserMove(move) {
    if (this.busy || !this.state) return;
    this.busy = true;
    const generation = this.generation;
    const fenBefore = this.state.fen;
    const gameId = this.state.clock?.game_id;
    const startedAt = Date.now();
    this._switchClockToEngine();
    this._lock(THINKING, 'thinking');

    try {
      // Espera mínima = animación de la jugada del usuario, para que no se solapen.
      const [response] = await Promise.all([
        this.bridge.sendMove(move.uci, fenBefore, gameId),
        sleep(this.board.animationMs),
      ]);
      if (generation !== this.generation) return;
      const reply = response.engine_move ? await planReply(response, fenBefore, startedAt) : null;
      await this._reveal(response, generation, reply);
    } catch (err) {
      if (generation !== this.generation) return;
      // Jugada rechazada o error de red: volver al estado real del servidor.
      console.warn('Jugada no aplicada:', err);
      if (err.body?.fen) this._apply(err.body);
      else await this._load(() => this.bridge.getGame());
    } finally {
      if (generation === this.generation) this.busy = false;
    }
  }

  async _reveal(state, generation, reply) {
    if (generation !== this.generation) return;
    const remaining = reply ? reply.deadline - Date.now() : 0;
    if (remaining > 0) {
      storeReply(reply);
      this.board.setPosition(reply.beforeFen, { lastMove: reply.previous });
      this.board.setCheck(reply.beforeCheck ? reply.color[0] : null);
      this._lock(THINKING, 'thinking');
      await sleep(remaining);
    }
    if (generation !== this.generation) return;
    if (reply && (remaining > 0 || state.engine_move)) {
      this.board.playUci(reply.uci, { source: 'engine' });
    }
    storeReply(null);
    this._apply(state);
  }

  /**
   * Cambio optimista del reloj al hacer una jugada válida: el reloj del humano
   * queda fijo en su resto actual y el del motor empieza a descontar, sin
   * esperar la respuesta del servidor. Al llegar el estado oficial, `_apply`
   * reconcilia los tiempos sin duplicar descuentos.
   */
  _switchClockToEngine() {
    const clock = this.state?.clock;
    const userColor = this.state?.user_color;
    if (!clock || !userColor || clock.active !== userColor || this.state.game_over) return;
    const now = performance.now();
    const remaining = (color) => Math.max(
      0, clock[`${color}_ms`] - (clock.active === color ? now - this.clockAt : 0));
    this.optimisticClock = {
      game_id: clock.game_id,
      at: now,
      active: userColor === 'white' ? 'black' : 'white',
      ms: { white: remaining('white'), black: remaining('black') },
    };
    this._paintClocks();
  }

  /** Refleja en el tablero y en el indicador el estado recibido del backend. */
  _apply(state, { lastMove = state.last_move?.uci ?? null } = {}) {
    this.state = state;
    const now = performance.now();
    this.clockAt = now;
    const optimistic = this.optimisticClock;
    if (state.clock && optimistic?.game_id === state.clock.game_id
        && state.clock.active === optimistic.active) {
      // La respuesta trae los tiempos al momento en que el servidor generó la
      // foto (puede llegar después de que el motor ya jugó): se conserva el
      // tiempo que el reloj del motor ya mostró descontando, en vez de
      // resetearlo a la recepción. El resto inactivo adopta el valor oficial.
      const official = state.clock[`${optimistic.active}_ms`];
      this.clockAt = Math.min(now, optimistic.at + (optimistic.ms[optimistic.active] - official));
    }
    this.optimisticClock = null;
    this._paintClocks();
    this.board.setPosition(state.fen, { lastMove });
    this.board.setCheck(state.check ? (state.turn === 'white' ? 'w' : 'b') : null);

    if (state.game_over) {
      this.board.setMovable({ enabled: false });
      this._setStatus(this._endMessage(state), 'over');
    } else if (state.turn === state.user_color) {
      this.board.setMovable({ enabled: true, color: state.user_color[0], legalMoves: state.legal_moves });
      this._setStatus(state.check ? 'Jaque. Tu turno' : 'Tu turno', state.check ? 'check' : 'user');
    } else {
      this._lock(THINKING, 'thinking');
    }
  }

  _paintClocks() {
    const clock = this.state?.clock;
    const now = performance.now();
    const optimistic = this.optimisticClock?.game_id === clock?.game_id ? this.optimisticClock : null;
    const activeColor = optimistic ? optimistic.active : clock?.active;
    let expired = false;
    for (const { color, face, time } of this.clockFaces) {
      const active = activeColor === color;
      let label = '–:––';
      if (clock) {
        const base = optimistic ? optimistic.ms[color] : clock[`${color}_ms`];
        const since = optimistic ? optimistic.at : this.clockAt;
        const remaining = Math.max(0, base - (active ? now - since : 0));
        const seconds = Math.ceil(remaining / 1000);
        label = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
        expired ||= active && remaining === 0;
      }
      if (time.textContent !== label) time.textContent = label;
      face.classList.toggle('is-active', active);
    }
    const engineThinking = activeColor && activeColor !== this.state.user_color;
    if (!document.hidden && (engineThinking || expired)) this._refreshTimed();
  }

  async _refreshTimed() {
    const prior = this.state;
    const now = performance.now();
    if (!prior?.clock?.active || this.busy || this.readingClock || now < this.pollAfter) return;
    this.readingClock = true;
    this.pollAfter = now + 250;
    const generation = this.generation;
    try {
      const state = await this.bridge.getGame();
      if (generation !== this.generation || this.busy || this.state !== prior) return;
      const sameGame = state.clock?.game_id === prior.clock.game_id;
      if (sameGame && state.fen === prior.fen && state.status === prior.status) {
        this.state = state;
        this.clockAt = performance.now();
        return;
      }
      if (!sameGame) {
        this.board.setOrientation(state.user_color);
      } else if (prior.turn !== prior.user_color && state.turn === state.user_color && state.last_move) {
        this.board.playUci(state.last_move.uci, { source: 'engine' });
      }
      this._apply(state);
    } catch { /* El servidor confirma el resultado cuando se restablece la conexión. */ }
    finally { this.readingClock = false; }
  }

  _endMessage(state) {
    if (state.status === 'timeout') {
      return state.winner === state.user_color ? '¡Ganaste por tiempo!' : 'Perdiste por tiempo.';
    }
    if (state.status === 'engine_error') return 'El motor no pudo responder. Probá con una partida nueva.';
    if (state.status === 'checkmate') {
      return state.winner === state.user_color ? 'Jaque mate. ¡Ganaste!' : 'Jaque mate. Ganó nk_martin.';
    }
    return DRAW_MESSAGES[state.termination] ?? 'Tablas.';
  }

  _lock(text, kind) {
    this.board.setMovable({ enabled: false });
    this._setStatus(text, kind);
  }

  _showError(err) {
    console.error(err);
    this.board.setMovable({ enabled: false });
    this._setStatus('Sin conexión con el servidor. Probá reiniciar la partida.', 'error');
  }

  _setStatus(text, kind) {
    this.statusEl.dataset.state = kind;
    this.statusTextEl.textContent = text;
  }
}
