/**
 * main.js — Punto de entrada: crea el tablero, el puente con el backend y
 * el controlador de la partida, y conecta los botones de la página.
 */

import { ChessBoard } from './board.js';
import { EngineBridge } from './engine-bridge.js';
import { GameController } from './game.js';

const boardElement = document.getElementById('board');
const board = new ChessBoard(boardElement);
const playSurface = document.getElementById('play-surface');
board.on('orientation', (color) => { playSurface.dataset.orientation = color; });
const bridge = new EngineBridge();
const game = new GameController({
  board,
  bridge,
  statusEl: document.getElementById('status'),
  clockEl: playSurface,
});

const colorSelect = document.getElementById('user-color');
const timeSelect = document.getElementById('time-control');
document.getElementById('btn-reset').addEventListener('click', () => game.newGame(colorSelect.value, Number(timeSelect.value)));
document.getElementById('btn-flip').addEventListener('click', () => board.flip());

const pieces = document.getElementById('piece-style');
const palette = document.getElementById('board-style');
for (const [select, key, apply] of [
  [pieces, 'chessopus.pieces', (style) => {
    for (const color of 'wb') {
      for (const kind of 'KQRBNP') {
        const piece = color + kind;
        const property = `--piece-${piece}`;
        if (style === 'classic') boardElement.style.removeProperty(property);
        else boardElement.style.setProperty(property, `url("/static/img/piece-themes/${style}/${piece}.svg")`);
      }
    }
  }],
  [palette, 'chessopus.board', (style) => { boardElement.dataset.boardStyle = style; }],
]) {
  try {
    const saved = localStorage.getItem(key);
    if (Array.from(select.options).some((option) => option.value === saved)) select.value = saved;
  } catch { /* La apariencia se puede cambiar aunque el almacenamiento esté bloqueado. */ }
  apply(select.value);
  select.addEventListener('change', () => {
    apply(select.value);
    try { localStorage.setItem(key, select.value); } catch { /* Preferencia de esta sesión. */ }
  });
}

game.start().then(() => {
  if (game.state) colorSelect.value = game.state.user_color;
  if (game.state?.clock) timeSelect.value = String(game.state.clock.minutes);
});

// Acceso desde la consola del navegador para depuración.
window.chessClone = { board, bridge, game };
