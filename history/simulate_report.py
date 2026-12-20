"""Compara la conducta en partidas simuladas con las tasas humanas reales.

Humanos: decisiones de validation+foldc (flags sobre sus jugadas reales).
Simuladas: solo jugadas del modelo final (en selfplay, ambas; contra otras
versiones, las del final segun el color asignado; contra Stockfish, las del
clon). Agrupa por fase y calcula brechas en puntos porcentuales.
"""

import json
import pickle
from collections import defaultdict

import numpy as np

from engine.habits import flags
from engine.style_features import FEATURES
from . import cycles as C
from .simulate import GAMES

FLAG_NAMES = [
    "capture", "check", "development", "recapture", "material_offer",
    "passed", "doubled", "pawn", "equal_capture",
]


def human_rates():
    out = {}
    for group, ids in (("validation", C.RECENT_SPLITS["validation"]), ("foldc", C.fold_c())):
        games = C.load(group, ids)
        agg = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
        for game in games:
            for rec in game:
                fl = flags(rec["rows"])[rec["chosen"]]
                phase = ("opening", "middle", "ending")[rec["phase"]]
                vals = dict(
                    capture=fl[3], check=fl[0], development=fl[5], recapture=fl[4],
                    material_offer=fl[2], passed=fl[6], doubled=fl[7], pawn=fl[8],
                    equal_capture=fl[9], castle=float(rec["rows"][rec["chosen"], FEATURES.index("castle")]),
                )
                for scope in ("all", phase):
                    for k, v in vals.items():
                        agg[scope][k][0] += float(v)
                        agg[scope][k][1] += 1
        out[group] = {
            scope: {k: v[0] / v[1] for k, v in vals.items()}
            for scope, vals in agg.items()
        }
    return out


def final_moves(record):
    """Entradas de behavior que pertenecen al modelo final."""
    beh = record["behavior"]
    if record["kind"] == "selfplay":
        return beh
    if record["kind"] == "vs_stockfish":
        return beh
    # clone vs clone: behavior[i] es la jugada del ply i (0 = blancas)
    if record["label"] == "final_white":
        return beh[0::2]
    return beh[1::2]


def sim_rates():
    groups = {}
    records = [json.loads(l) for l in GAMES.read_text(encoding="utf-8").splitlines() if l.strip()]
    by = defaultdict(list)
    for r in records:
        by[(r["kind"], r["label"])].append(r)
    for key, rs in sorted(by.items()):
        agg = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
        mate_rate = []
        for r in rs:
            for b in final_moves(r):
                phase = ("opening", "middle", "ending")[b["phase"]]
                for scope in ("all", phase):
                    for k in FLAG_NAMES + ["castle"]:
                        agg[scope][k][0] += float(b[k])
                        agg[scope][k][1] += 1
        groups[str(key)] = {
            "n_games": len(rs),
            "rates": {
                scope: {k: (v[0] / v[1] if v[1] else None) for k, v in vals.items()}
                for scope, vals in agg.items()
            },
            "results": {r: sum(1 for x in rs if x["result"] == r) for r in set(x["result"] for x in rs)},
            "mean_ply": float(np.mean([r["ply"] for r in rs])),
        }
    return groups


def main():
    human = human_rates()
    sim = sim_rates()
    report = dict(human=human, simulated=sim)
    gaps = {}
    for key, g in sim.items():
        for scope in ("all", "opening", "middle", "ending"):
            if scope in g["rates"] and scope in human["validation"]:
                gaps[f"{key}.{scope}"] = {
                    k: (g["rates"][scope][k] - human["validation"][scope][k])
                    for k in FLAG_NAMES + ["castle"]
                    if g["rates"][scope][k] is not None
                }
    report["gaps_vs_human_validation_pp"] = {
        k: {f: round(v * 100, 2) for f, v in vals.items()} for k, vals in gaps.items()
    }
    (C.OUT / "sim" / "behavior-report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["gaps_vs_human_validation_pp"], indent=1)[:3500], flush=True)


if __name__ == "__main__":
    main()
