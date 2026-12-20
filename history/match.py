"""Mide la fuerza relativa del clon en partidas completas contra una referencia local."""

import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os

import chess.engine

from engine.personal import PersonalEngine
from engine.probe import executable
from game.state import game_outcome
from .archive import digest, write_json
from .importer import ROOT


REFERENCE_ELO = 1500
NODES = 8000


@lru_cache(maxsize=1)
def player(model):
    return PersonalEngine(model)


def play(task):
    index, model = task
    clone = player(model)
    clone.rng.seed(index)
    color = index % 2 == 0
    board = chess.Board()
    with chess.engine.SimpleEngine.popen_uci(executable()) as rival:
        if rival.id["name"] != "Stockfish 19":
            raise ValueError("El rival del ensayo debe ser Stockfish 19")
        rival.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True,
                         "UCI_Elo": REFERENCE_ELO})
        while (outcome := game_outcome(board)) is None:
            if board.turn == color:
                move = clone.choose_move(board).move
            else:
                move = rival.play(board, chess.engine.Limit(nodes=NODES)).move
            board.push(move)
    return {
        "clone_seed": index, "clone_color": chess.COLOR_NAMES[color],
        "result": outcome.result(), "termination": outcome.termination.name,
        "score": 0.5 if outcome.winner is None else float(outcome.winner == color),
        "moves": " ".join(move.uci() for move in board.move_stack),
    }


def main(model=ROOT / "clone.zip", output=ROOT / "match.json"):
    fingerprint = digest(model.read_bytes())
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        games = list(pool.map(play, ((i, model) for i in range(48))))
    scores = [game["score"] for game in games]
    score = sum(scores) / len(scores)
    equivalent = REFERENCE_ELO + 400 * math.log10(score / (1 - score)) if 0 < score < 1 else None
    if digest(model.read_bytes()) != fingerprint:
        raise ValueError("Cambió el modelo durante el ensayo")
    write_json(output, {
        "model_sha256": fingerprint, "opponent": "Stockfish 19",
        "uci_elo": REFERENCE_ELO, "nodes_per_opponent_move": NODES,
        "wins": scores.count(1), "draws": scores.count(0.5), "losses": scores.count(0),
        "score": score, "local_elo_estimate": equivalent, "games": games,
    })


if __name__ == "__main__":
    main()
