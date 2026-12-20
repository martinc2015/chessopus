"""Sensibilidad a profundidad, auditoría de repertorio y diagnóstico de finales."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import random
from unittest.mock import patch

import chess
import chess.engine
import numpy as np

from engine.personal import PersonalEngine, position_key
from engine.probe import local_probe
from engine.style_features import phase
from history.archive import write_json
from history.cycles import RECENT_SPLITS, fold_c
from history.simulate import play_clone_game
from . import MODELS, OUT, ROOT, V4
from .data import arrays, ledger, read_games
from .evaluate import behavior, decompose_endings, report
from .run import engine_probs


@lru_cache(maxsize=1)
def active():
    return PersonalEngine(MODELS["stage2"])


def stockfish(board, depth, multipv=None):
    info = local_probe().analyse(board.copy(stack=False), chess.engine.Limit(depth=depth),
                                 multipv=multipv, game=object())
    if multipv is None:
        return int(info["score"].pov(board.turn).score(mate_score=1000))
    return {v["pv"][0]: int(v["score"].pov(board.turn).score(mate_score=1000)) for v in info}


def deep_audit(task):
    game, r = task
    board = chess.Board(r["fen"])
    moves = list(board.legal_moves)
    last = chess.Move.from_uci(r["prev"]) if r["prev"] else None
    before = np.clip(stockfish(board, 8), -1000, 1000).item()
    depth8 = stockfish(board, 8, len(moves))
    tactical = np.array([np.clip(depth8[m], -1000, 1000) for m in moves])
    losses = tactical.max() - tactical
    with patch("engine.personal.tactical_values", return_value=r["tactical"]):
        with patch("engine.probe.losses", return_value=r["loss"]):
            p = active().probabilities(board, previous=last)[1]
        with patch("engine.probe.losses", return_value=losses):
            p8 = active().probabilities(board, previous=last)[1]
        with patch("engine.probe.losses", return_value=np.zeros(len(moves))):
            p0 = active().probabilities(board, previous=last)[1]
    actual = r["actual"]
    board.push(moves[actual])
    after = -np.clip(stockfish(board, 8), -1000, 1000).item() if not board.is_game_over() else int(
        1000 if board.is_checkmate() else 0)
    board.pop()
    return dict(game=game, fen=r["fen"], stage=phase(board), chosen=r["options"][actual],
        before=before, after_human=after, after_model=float(p @ tactical),
        d5_human_loss=float(r["loss"][actual]), d8_human_loss=int(losses[actual]),
        d8_model_loss=float(p @ losses), d8_model_loss_using_d8=float(p8 @ losses),
        top1_d5=bool(p.argmax() == actual), top1_d8=bool(p8.argmax() == actual),
        top1_zero_loss=bool(p0.argmax() == actual), human_move_p_d5=float(p[actual]),
        human_move_p_d8=float(p8[actual]), human_move_p_zero_loss=float(p0[actual]),
        stockfish_top1=bool(tactical.argmax() == actual))


def historical_sample(task):
    r, own, opponent = task
    white, black = (own, opponent) if r["label"] != "final_black" else (opponent, own)
    replay = play_clone_game(dict(task=r["task"], kind=r["kind"], seed=20000+r["task"]),
                             white, black, r["label"])
    keys = ("moves", "result", "termination", "behavior")
    return dict(task=r["task"], kind=r["kind"], identical={k: replay[k] == r[k] for k in keys})


def main():
    tape = ledger()
    games = read_games(tape, [len(tape)-130, len(tape)])
    base = active()
    book = {key: [sum(count.values()), {}] for key, count in base.policy["positions"].items()}
    data = arrays(games, True)
    p = engine_probs(base, games)
    metrics, _ = report(p, games, data, book)
    style = behavior(p, games, data, book)
    history = json.loads((OUT / "audit-simulation.json").read_bytes())
    val_ids = set(RECENT_SPLITS["validation"])
    val = [g for g in games if g["id"] in val_ids]
    matched = decompose_endings(val, history["selfplay_endings"])
    write_json(OUT / "active-style.json", dict(metrics=metrics, conditional=style,
        same_cohort_endgames=matched, validation_n=len(val)))
    by_phase = defaultdict(list)
    for game in games:
        for r in game["records"]:
            board = chess.Board(r["fen"])
            key = position_key(r["fen"])
            if len(r["options"]) > 1 and key not in book:
                by_phase[phase(board)].append((game["id"], r))
    rng = random.Random(31374)
    tasks = [fixture for stage in range(3) for fixture in rng.sample(by_phase[stage], 100)]
    simulations = []
    with (V4 / "sim/games.jsonl").open(encoding="utf-8") as fh:
        counts = defaultdict(int)
        for line in fh:
            r = json.loads(line)
            kind = r["kind"]
            if kind != "vs_stockfish" and counts[kind] < 4:
                other = {"selfplay": MODELS["stage2"], "vs_active_v2": MODELS["v3"],
                         "vs_v1": ROOT / "clone.zip"}[kind]
                simulations.append((r, str(MODELS["stage2"]), str(other)))
                counts[kind] += 1
            if len(simulations) == 12:
                break
    with ProcessPoolExecutor(max_workers=4) as pool:
        replays = list(pool.map(historical_sample, simulations))
        write_json(OUT / "audit-sim-regeneration.json", replays)
        observations = list(pool.map(deep_audit, tasks, chunksize=4))
    columns = [field for field in observations[0] if field not in ("game", "fen", "stage", "chosen")]
    means = {str(stage): {key: float(np.mean([r[key] for r in observations if r["stage"] == stage]))
                          for key in columns} for stage in range(3)}
    write_json(OUT / "tactical-sensitivity.json", dict(means=means, positions=observations, depth=8))


if __name__ == "__main__":
    main()
