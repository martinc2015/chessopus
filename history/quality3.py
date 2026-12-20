"""Errores caracteristicos: humano vs esperado del modelo final (SF d5 cacheado)."""

import numpy as np

from engine.personal import PersonalEngine, position_key
from . import cycles as C
from .cycle3 import load_v2
from .archive import write_json


def analyze(games, engine):
    probs = C.stack_probs(
        games, engine,
        habits_policy=engine.policy["habits"],
        habit_w=engine.policy["habit_weights"], extended=True,
    )
    out = {}
    for scope in ("all", "opening", "middle", "ending", "white", "black"):
        human, expected = [], []
        for game, pg in zip(games, probs):
            for rec, (p, kind) in zip(game, pg):
                phase = ("opening", "middle", "ending")[rec["phase"]]
                color = "white" if rec["white"] else "black"
                if scope not in ("all", phase, color):
                    continue
                loss = rec["loss"]
                human.append(loss[rec["chosen"]])
                expected.append(float(p @ loss))
        if human:
            h = np.array(human); e = np.array(expected)
            out[scope] = dict(
                n=len(h),
                human_mean_cp=float(h.mean()),
                model_expected_cp=float(e.mean()),
                human_ge50=float((h >= 50).mean()),
                model_ge50=float(np.mean([float(pg_) for pg_ in e]) * 0 + np.mean(e >= 50)),
                human_ge100=float((h >= 100).mean()),
                human_ge200=float((h >= 200).mean()),
            )
            # tasas del modelo como masa esperada (no fraccion de medias)
    # masa esperada por umbral, calculada bien abajo
    for scope in ("all", "opening", "middle", "ending", "white", "black"):
        vals = {k: [] for k in (50, 100, 200)}
        for game, pg in zip(games, probs):
            for rec, (p, kind) in zip(game, pg):
                phase = ("opening", "middle", "ending")[rec["phase"]]
                color = "white" if rec["white"] else "black"
                if scope not in ("all", phase, color):
                    continue
                for t in vals:
                    vals[t].append(float(p @ (rec["loss"] >= t)))
        if scope in out:
            for t in vals:
                out[scope][f"model_ge{t}"] = float(np.mean(vals[t]))
            out[scope].pop("model_ge50", None)
            out[scope]["model_ge50"] = float(np.mean(vals[50]))
    return out


def opening_fidelity(engine):
    import chess

    def dist(board):
        key = position_key(board.fen())
        counts = engine.policy.get("recent_book", {}).get(key, {})
        total = sum(counts.values())
        return {m: round(v / total, 4) for m, v in sorted(counts.items(), key=lambda kv: -kv[1])[:5]} if total else {}
    out = {"white_start": dist(chess.Board())}
    for first in ("e2e4", "d2d4", "c2c4", "g1f3"):
        b = chess.Board()
        b.push_uci(first)
        out[f"black_vs_{first}"] = dist(b)
    return out


def main():
    engine = PersonalEngine(str(C.OUT / "final.zip"))
    val = load_v2("validation", C.RECENT_SPLITS["validation"])
    foldc = load_v2("foldc", C.fold_c())
    report = dict(
        validation=analyze(val, engine),
        foldc=analyze(foldc, engine),
        openings=opening_fidelity(engine),
        model_sha256=engine.sha256,
    )
    write_json(C.OUT / "quality-final.json", report)
    for name in ("validation", "foldc"):
        print(name, report[name]["all"], flush=True)
    print(report["openings"], flush=True)


if __name__ == "__main__":
    main()
