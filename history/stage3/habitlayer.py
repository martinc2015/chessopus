"""Piloto exploratorio: capa de habitos estilo produccion sobre candidatos guardados.

Reproduce el objetivo de ``fit_habits_param`` (log-verosimilitud, recompensa a
mean_p y momentos de estilo/calidad) sobre los logits del perfil guardado de
cada candidato, entrenando solo en la ventana de calibracion. La seleccion
interna solo informa; no modifica outer.json ni el ganador externo congelado.
"""

import argparse
import math
from collections import defaultdict

import chess
import numpy as np
from scipy.optimize import minimize

from engine.habits import design_extended, motifs
from engine.personal import position_key
from history.archive import write_json
from . import OUT
from .data import arrays, ledger, read_games, repertoire, windows
from .evaluate import behavior, labels, report
from .model import Candidate, calibration_matrix
from .run import gate


def habit_prefs(train):
    played, seen = defaultdict(float), defaultdict(float)
    latest = train[-1]["date"]
    for game in train:
        weight = max(0.015, 2 ** ((game["date"] - latest) / (90 * 86400)))
        for r in game["records"]:
            moves = [chess.Move.from_uci(m) for m in r["options"]]
            for i, keys in enumerate(motifs(chess.Board(r["fen"]), moves)):
                for key in keys:
                    seen[key] += weight / len(moves)
                    if i == r["actual"]:
                        played[key] += weight
    return {k: math.log((played[k] + 3) / (n + 3)) for k, n in seen.items() if n >= .25}


def designs_with_raw(candidate, data, prefs):
    raw_all = candidate.raw(data["rows"])
    raws = np.split(raw_all, np.cumsum(data["sizes"])[:-1])
    matrix, _ = calibration_matrix(raw_all, data["rows"], data["sizes"], candidate.profile,
                                   data["loss"], data["tactical"])
    logits = np.split(matrix @ candidate.weights, np.cumsum(data["sizes"])[:-1])
    losses = np.split(data["loss"], np.cumsum(data["sizes"])[:-1])
    output = []
    for base, raw, loss, record in zip(logits, raws, losses, data["records"]):
        board = chess.Board(record["fen"])
        moves = [chess.Move.from_uci(u) for u in record["options"]]
        output.append(design_extended(base, raw, loss, record["rows"], board, moves, prefs))
    return output


def fit_weights(blocks, chosen, losses, keep, top1_w=4.0, moment_w=30.0, reg=0.012):
    xs = [b for b, k in zip(blocks, keep) if k]
    sizes = np.array([len(x) for x in xs])
    picked = [c for c, k in zip(chosen, keep) if k]
    loss_fit = np.concatenate([l for l, k in zip(losses, keep) if k])
    x = np.concatenate(xs).astype(float)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    chosen_idx = starts + np.array(picked)
    style = np.column_stack((loss_fit >= 100, loss_fit >= 200,
                             np.minimum(loss_fit, 500) / 500, x[:, 6:]))
    prior = np.zeros(x.shape[1])
    prior[0] = 1.0

    def objective(w):
        logits = x @ w
        e = np.exp(logits - np.repeat(np.maximum.reduceat(logits, starts), sizes))
        p = e / np.repeat(np.add.reduceat(e, starts), sizes)
        gap = (p @ style) / len(sizes) - style[chosen_idx].mean(axis=0)
        return (-np.log(np.maximum(p[chosen_idx], 1e-50)).mean()
                - top1_w * p[chosen_idx].mean()
                + moment_w * float(gap @ gap)
                + reg * float(((w - prior) ** 2).sum()))

    bounds = [(0.5, 2.8), (0.05, 2.0)] + [(-2, 2)] * (x.shape[1] - 2)
    result = minimize(objective, prior, method="L-BFGS-B", bounds=bounds)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--candidates", default="point_depth10.stockfish,list_base.stockfish,list_position.stockfish")
    parser.add_argument("--top1-w", type=float, default=4.0)
    parser.add_argument("--moment-w", type=float, default=30.0)
    parser.add_argument("--reg", type=float, default=0.012)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    rows = ledger()
    fold = next(f for f in windows(rows) if f["index"] == args.fold)
    root = OUT / f"fold-{fold['index']}"
    train, cal_games, selection = (read_games(rows, fold[k]) for k in ("train", "calibration", "selection"))
    cal, sel = arrays(cal_games, True), arrays(selection, True)
    book = repertoire(train, 90)
    buckets = list(labels(selection, book))
    import json as _json
    control_report = _json.loads((root / "control.json").read_bytes())
    prefs = habit_prefs(train)
    print(f"habits prefs={len(prefs)}", flush=True)
    cal_losses = np.split(cal["loss"], np.cumsum(cal["sizes"])[:-1])
    keep = []
    for record in cal["records"]:
        count = book.get(position_key(record["fen"]), [0])[0]
        keep.append(count == 0 and len(record["options"]) >= 2)
    attempts = []
    for name in args.candidates.split(","):
        path = root / f"{name}.opus"
        if not path.exists():
            print("sin artefacto", name, flush=True)
            continue
        candidate = Candidate.load(path)
        cal_blocks = designs_with_raw(candidate, cal, prefs)
        weights = fit_weights(cal_blocks, cal["chosen"], cal_losses, keep,
                              top1_w=args.top1_w, moment_w=args.moment_w, reg=args.reg)
        sel_blocks = designs_with_raw(candidate, sel, prefs)
        probabilities = []
        for block, key, record in zip(sel_blocks, sel["keys"], sel["records"]):
            probabilities.append(candidate.mix_book(block @ weights, key, record["options"]))
        metrics, _ = report(probabilities, selection, sel, book, buckets)
        attempts.append(dict(candidate=name, weights=weights.tolist(),
                             selection_all=metrics["all"],
                             selection_unseen={k: metrics[k] for k in metrics if k.startswith("unseen")},
                             gate=gate(metrics, control_report)))
        print(name, "top1=", metrics["all"]["top1"], "mean_p=", metrics["all"]["mean_p"],
              "ll=", metrics["all"]["log_loss"], "gate=", attempts[-1]["gate"], flush=True)
        if metrics["all"]["top1"] >= control_report["all"]["top1"]:
            beh = behavior(probabilities, selection, sel, book)
            attempts[-1]["behavior"] = {k: beh.get(k) for k in
                ("all.capture", "all.check", "all.queen_trade", "all.rook_trade",
                 "all.bishop_for_knight", "all.pawn_exchange", "ending.capture", "ending.check")}
    result = dict(fold=fold, scope="selection_only_exploratory",
                  objective=dict(top1_w=args.top1_w, moment_w=args.moment_w, reg=args.reg),
                  note="Objetivo tipo produccion sobre logits guardados; ajuste solo en calibracion.",
                  control_selection=control_report["all"], attempts=attempts)
    write_json(OUT / f"pilot-habitlayer-{fold['index']}{args.tag}.json", result)
    print("attempts=", len(attempts), flush=True)


if __name__ == "__main__":
    main()
