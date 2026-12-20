"""Piloto exploratorio de ensamble control+candidato, separado del protocolo congelado.

La mezcla (aritmética o geométrica) se elige unicamente por log-loss en la
ventana de calibracion de cada fold; la seleccion interna solo se usa para
informar. No modifica outer.json ni el ganador externo congelado.
"""

import argparse
import json

import numpy as np

from engine.personal import PersonalEngine
from history.archive import write_json
from . import OUT
from .data import arrays, ledger, read_games, repertoire, windows
from .evaluate import behavior, candidate_probabilities, labels, report
from .model import Candidate
from .run import engine_probs, gate


def logloss(probabilities, chosen):
    return float(np.mean([-np.log(max(1e-12, p[int(j)])) for p, j in zip(probabilities, chosen)]))


def mix(control, candidate, weight, kind):
    if kind == "arithmetic":
        return [(1 - weight) * p + weight * q for p, q in zip(control, candidate)]
    output = []
    for p, q in zip(control, candidate):
        logits = (1 - weight) * np.log(np.maximum(p, 1e-300)) + weight * np.log(np.maximum(q, 1e-300))
        logits = logits - logits.max()
        values = np.exp(logits)
        output.append(values / values.sum())
    return output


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
    attempts = []
    for path in sorted(root.glob("*.opus")):
        name = path.stem
        candidate = Candidate.load(path)
        cand_cal = candidate_probabilities(candidate, cal)
        cand_sel = candidate_probabilities(candidate, sel)
        cand_report, _ = report(cand_sel, selection, sel, book, buckets)
        attempts.append(dict(candidate=name, kind="candidate_only", weight=1.0,
                             calibration_logloss=logloss(cand_cal, cal["chosen"]),
                             selection_all=cand_report["all"], gate=gate(cand_report, control_report)))
        for kind in ("arithmetic", "geometric"):
            best = None
            for weight in (0.1, 0.25, 0.4, 0.55, 0.7):
                mixed_cal = mix(ctrl_cal, cand_cal, weight, kind)
                value = logloss(mixed_cal, cal["chosen"])
                if best is None or value < best[0]:
                    best = (value, weight, mixed_cal)
            value, weight, _ = best
            mixed_sel = mix(ctrl_sel, cand_sel, weight, kind)
            metrics, _ = report(mixed_sel, selection, sel, book, buckets)
            attempts.append(dict(candidate=name, kind=kind, weight=weight,
                                 calibration_logloss=float(value),
                                 selection_all=metrics["all"],
                                 selection_unseen={k: metrics[k] for k in metrics if k.startswith("unseen")},
                                 gate=gate(metrics, control_report)))
        print(f"{name}: control top1={control_report['all']['top1']:.5f} "
              f"mean_p={control_report['all']['mean_p']:.5f}", flush=True)
    mixtures = [a for a in attempts if a["kind"] != "candidate_only"]
    selected = min(mixtures, key=lambda a: a["calibration_logloss"])
    # Conducta condicional de la seleccion para el control y el ganador por calibracion.
    sel_candidate = Candidate.load(root / f"{selected['candidate']}.opus")
    cand_sel = candidate_probabilities(sel_candidate, sel)
    mixed_sel = mix(ctrl_sel, cand_sel, selected["weight"], selected["kind"])
    keys = ("all.capture", "all.check", "all.queen_trade", "all.rook_trade",
            "all.bishop_for_knight", "all.pawn_exchange", "ending.capture", "ending.check",
            "ending.king_activity", "ending.passed_pawn", "ending.promote")
    ctrl_behavior = behavior(ctrl_sel, selection, sel, book)
    mix_behavior = behavior(mixed_sel, selection, sel, book)
    behavior_compare = {k: dict(control=ctrl_behavior.get(k), mixture=mix_behavior.get(k)) for k in keys}
    result = dict(fold=fold, scope="selection_only_exploratory",
                  note="La mezcla se elige por log-loss de calibracion; la seleccion solo informa.",
                  control_selection=control_report["all"],
                  control_calibration_logloss=logloss(ctrl_cal, cal["chosen"]),
                  selected=selected, attempts=attempts, behavior_selection=behavior_compare)
    write_json(OUT / f"pilot-ensemble-{fold['index']}.json", result)
    print("Seleccionado por calibracion:", selected["candidate"], selected["kind"], selected["weight"],
          "top1=", selected["selection_all"]["top1"], "mean_p=", selected["selection_all"]["mean_p"],
          "gate=", selected["gate"], flush=True)


if __name__ == "__main__":
    main()
