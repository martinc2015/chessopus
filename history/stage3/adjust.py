"""Piloto exploratorio de offsets por tipo de jugada sobre el control cronologico.

Los offsets se aprenden solo en la ventana de calibracion (log-verosimilitud por
grupo legal, con ridge de ``learn_weights``). La seleccion interna solo informa.
No modifica outer.json ni el ganador externo congelado.
"""

import argparse

import numpy as np

from engine.personal import PersonalEngine
from engine.style_features import FEATURES
from history.archive import write_json
from . import OUT
from .data import arrays, ledger, read_games, repertoire, windows
from .evaluate import behavior, labels, report
from .model import COL, grouped_softmax, indicators, learn_weights
from .run import engine_probs, gate

ACTS = ("capture", "check", "offer", "recapture", "queen_trade", "rook_trade",
        "bishop_for_knight", "pawn_exchange", "king", "passed_pawn", "castle", "development")


def design(probabilities, data):
    rows, sizes = data["rows"], data["sizes"]
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    logp = np.concatenate([np.log(np.maximum(p, 1e-300)) for p in probabilities])
    logp = logp - np.repeat(np.maximum.reduceat(logp, offsets if len(offsets) else np.array([0])), sizes)
    flags = indicators(rows).astype(float)
    piece, victim = rows[:, COL["piece"]], rows[:, COL["victim"]]
    ending = (rows[:, COL["phase"]] == 2).astype(float)
    promote = (rows[:, COL["promotion"]] > 0).astype(float)
    extra = np.column_stack((
        flags[:, 0] * ending, flags[:, 1] * ending, flags[:, 8] * ending,
        flags[:, 9] * ending, promote, promote * ending))
    names = list(ACTS) + ["ending_capture", "ending_check", "ending_king", "ending_passed", "promote", "ending_promote"]
    return np.column_stack((logp, flags, extra)), names


def apply(probabilities, data, weights):
    matrix, _ = design(probabilities, data)
    adjusted = grouped_softmax(matrix @ weights, data["sizes"])
    return np.split(adjusted, np.cumsum(data["sizes"])[:-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()
    rows = ledger()
    fold = next(f for f in windows(rows) if f["index"] == args.fold)
    root = OUT / f"fold-{fold['index']}"
    train, cal_games, selection = (read_games(rows, fold[k]) for k in ("train", "calibration", "selection"))
    cal, sel = arrays(cal_games, True), arrays(selection, True)
    book = repertoire(train, 90)
    buckets = list(labels(selection, book))
    ctrl_cal = engine_probs(PersonalEngine(root / "control.zip"), cal_games)
    ctrl_sel = engine_probs(PersonalEngine(root / "control.zip"), selection)
    control_report, _ = report(ctrl_sel, selection, sel, book, buckets)
    matrix, names = design(ctrl_cal, cal)
    moments = matrix[:, 1:]
    attempts = []
    for label, moment_weight in (("likelihood", 0), ("likelihood_moments15", 15)):
        weights = learn_weights(matrix, cal["sizes"], cal["chosen"],
                                moments if moment_weight else None, moment_weight)
        adjusted = apply(ctrl_sel, sel, weights)
        metrics, _ = report(adjusted, selection, sel, book, buckets)
        attempts.append(dict(variant=label, moment_weight=moment_weight,
                             weights={n: float(w) for n, w in zip(("base_logp", *names), weights)},
                             selection_all=metrics["all"],
                             selection_unseen={k: metrics[k] for k in metrics if k.startswith("unseen")},
                             gate=gate(metrics, control_report)))
        print(label, "top1=", metrics["all"]["top1"], "mean_p=", metrics["all"]["mean_p"],
              "gate=", attempts[-1]["gate"], flush=True)
    best = min(attempts, key=lambda a: a["selection_all"]["log_loss"])
    weights = np.array([best["weights"]["base_logp"]] + [best["weights"][n] for n in names])
    adjusted = apply(ctrl_sel, sel, weights)
    keys = ("all.capture", "all.check", "all.queen_trade", "all.rook_trade",
            "all.bishop_for_knight", "all.pawn_exchange", "ending.capture", "ending.check",
            "ending.king_activity", "ending.passed_pawn", "ending.promote")
    ctrl_behavior = behavior(ctrl_sel, selection, sel, book)
    adj_behavior = behavior(adjusted, selection, sel, book)
    result = dict(fold=fold, scope="selection_only_exploratory",
                  note="Offsets aprendidos solo en calibracion sobre probabilidades del control.",
                  control_selection=control_report["all"], attempts=attempts,
                  behavior_selection={k: dict(control=ctrl_behavior.get(k), adjusted=adj_behavior.get(k)) for k in keys})
    write_json(OUT / f"pilot-adjust-{fold['index']}.json", result)
    print("Mejor por log-loss de seleccion (solo informativo):", best["variant"], best["gate"], flush=True)


if __name__ == "__main__":
    main()
