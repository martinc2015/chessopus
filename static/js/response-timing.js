import { Chess } from './vendor/chess-1.4.0.js';
import { parseUci } from './board.js';

export const RANGES = {
  repertoire: [0.5, 2],
  obvious: [1, 3],
  normal: [3, 8],
  tactical: [8, 20],
  endgame: [5, 15],
};

const profiles = fetch(new URL('./response-timing-profile.json', import.meta.url))
  .then((response) => response.ok ? response.json() : {})
  .then((profile) => profile.seconds ?? {})
  .catch(() => ({}));

/** Evalúa la posición solo para marcar el ritmo visual, con la respuesta ya elegida. */
export function classify(position, uci, { book = false, book_move = book, probability = 0 } = {}) {
  const moves = position.moves({ verbose: true });
  const inCheck = position.isCheck();
  const pieces = position.board().flat().filter(Boolean);
  const endgame = pieces.length <= 12;
  const fullmove = Number(position.fen().split(' ')[5]);
  if (book_move && !endgame && fullmove <= 10) {
    return { category: 'repertoire', complexity: Math.min(1, moves.length / 55) };
  }
  if (moves.length === 1 || (inCheck && moves.length === 2)) {
    return { category: 'obvious', complexity: moves.length === 1 ? 0.18 : 0.45 };
  }

  const selected = moves.find((move) => move.lan === uci);
  if (selected?.san.endsWith('#')) return { category: 'obvious', complexity: 0.24 };

  const forcing = moves.filter((move) => move.captured || move.promotion || move.san.endsWith('+') || move.san.endsWith('#')).length;
  const opponent = position.turn() === 'w' ? 'b' : 'w';
  const defendedCapture = selected?.captured && position.isAttacked(selected.to, opponent);
  let complexity = Math.min(1, 0.42 * Math.min(moves.length / 42, 1)
    + 0.38 * Math.min(forcing / 8, 1) + (inCheck ? 0.14 : 0) + (defendedCapture ? 0.12 : 0));
  if (selected?.promotion) complexity = Math.max(complexity, 0.7);

  if (endgame) {
    const advancedPawn = pieces.some(({ type, color, square }) =>
      type === 'p' && (color === 'w' ? square[1] >= '6' : square[1] <= '3'));
    if (advancedPawn) complexity = Math.min(1, complexity + 0.22);
    if (complexity >= 0.42 || inCheck) return { category: 'endgame', complexity };
  } else if (complexity >= 0.64 || selected?.promotion || (inCheck && forcing >= 3)) {
    return { category: 'tactical', complexity };
  }
  const obvious = moves.length <= 3 || (probability >= 0.92 && complexity < 0.42);
  return { category: obvious ? 'obvious' : 'normal', complexity };
}

export function responseMs({ category, complexity }, samples = RANGES[category], draw = Math.random()) {
  const [low, high] = RANGES[category];
  const quantile = draw ** (1.55 - 1.10 * complexity);
  const offset = quantile * (samples.length - 1);
  const index = Math.min(Math.floor(offset), samples.length - 2);
  const seconds = samples[index] + (offset - index) * (samples[index + 1] - samples[index]);
  return Math.round(1000 * Math.min(high, Math.max(low, seconds)));
}

export async function planReply(state, fen, startedAt) {
  const reply = state.engine_move ?? state.last_move;
  const position = new Chess(fen);
  const previous = state.user_move?.uci ?? null;
  if (previous) position.move(parseUci(previous));
  const context = classify(position, reply.uci, reply.search);
  const delay = context.category === 'repertoire' ? 0 : responseMs(context, (await profiles)[context.category]);
  return {
    finalFen: state.fen,
    beforeFen: position.fen(),
    beforeCheck: position.isCheck(),
    previous,
    uci: reply.uci,
    color: reply.color,
    deadline: startedAt + delay,
  };
}
