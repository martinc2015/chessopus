"""Ciclo 1: capa de habitos extendida y mezclas afinadas solo en calibracion."""

import json
import numpy as np
from scipy.optimize import minimize

from engine.habits import design
from engine.personal import PersonalEngine
from engine.style_features import FEATURES
from . import cycles as C
from .archive import write_json


def extra_cols(rec):
    from engine.habits import flags

    ll = np.log1p(rec["loss"] / 50.0)
    fl = flags(rec["rows"])
    return np.column_stack(
        (
            rec["loss"] >= 100,
            rec["loss"] >= 200,
            ll * fl[:, 3],
            ll * fl[:, 0],
            ll * fl[:, 2],
            ll * fl[:, 5],
            ll * fl[:, 8],
            ll * fl[:, 9],
        )
    )


def behavior_rates(games, probs_games):
    """Frecuencia humana vs esperada del modelo en flags observables."""
    from engine.habits import flags

    idx = {n: i for i, n in enumerate(FEATURES)}
    names = ["capture", "check", "castle", "development", "recapture",
             "material_offer", "passed_pawn", "doubled_pawn", "pawn_move"]
    totals = {n: [0.0, 0.0, 0] for n in names}
    by_piece = {}
    for game, probs in zip(games, probs_games):
        for rec, (p, kind) in zip(game, probs):
            if kind == "book":
                continue
            rows = rec["rows"]
            fl = {
                "capture": rows[:, idx["victim"]] > 0,
                "check": rows[:, idx["check"]] > 0,
                "castle": rows[:, idx["castle"]] > 0,
                "development": rows[:, idx["development"]] > 0,
                "recapture": rows[:, idx["recapture"]] > 0,
                "material_offer": rows[:, idx["material_offer"]] > 0,
                "passed_pawn": rows[:, idx["passed_pawn"]] > 0,
                "doubled_pawn": rows[:, idx["doubled_pawn"]] > 0,
                "pawn_move": rows[:, idx["piece"]] == 1,
            }
            a = rec["chosen"]
            for n, mask in fl.items():
                totals[n][0] += float(mask[a])
                totals[n][1] += float(p @ mask)
                totals[n][2] += 1
            piece = int(rows[a, idx["piece"]])
            by_piece.setdefault(piece, [0, 0.0, 0])
            by_piece[piece][0] += 1
            by_piece[piece][1] += float(p @ (rows[:, idx["piece"]] == piece))
            by_piece[piece][2] += 1
    return {
        n: dict(human=h / m, model=e / m, n=m) for n, (h, e, m) in totals.items()
    }, {str(k): dict(human=v[0] / v[2], model=v[1] / v[2], n=v[2]) for k, v in by_piece.items()}


def mean_p_subset(games_probs, kind=None, phase=None):
    vals = []
    for game, probs in zip(games_probs[0], games_probs[1]):
        for rec, (p, k) in zip(game, probs):
            if kind and k != kind:
                continue
            if phase is not None and rec["phase"] != phase:
                continue
            vals.append(p[rec["chosen"]])
    return float(np.mean(vals)) if vals else None, len(vals)


def main():
    cal = C.load("calibration", C.RECENT_SPLITS["calibration"])
    val = C.load("validation", C.RECENT_SPLITS["validation"])
    engine = PersonalEngine(C.ACTIVE)
    prefs = engine.policy["habits"]
    out = {}

    # E0 activo (reproducido)
    p0_val = C.stack_probs(val, engine, prefs, engine.policy["habit_weights"])
    p0_cal = C.stack_probs(cal, engine, prefs, engine.policy["habit_weights"])
    out["E0_active_val"] = C.evaluate(val, p0_val)

    # E1 reajuste habitos original (16) sobre cal65
    w16, fun16, n16 = C.fit_habits(cal, engine, prefs, extended=False)
    p1_val = C.stack_probs(val, engine, prefs, w16)
    out["E1_refit16_val"] = C.evaluate(val, p1_val)
    out["E1_fit"] = dict(fun=fun16, n=n16, w=w16)

    # E2 habitos extendidos (24): fit_habits usa cycles.extended_design (mismo extra)
    w24, fun24, n24 = C.fit_habits(cal, engine, prefs, extended=True)
    p2_val = C.stack_probs(val, engine, prefs, w24, extended=True)
    out["E2_extended_val"] = C.evaluate(val, p2_val)
    out["E2_fit"] = dict(fun=fun24, n=n24, w=w24)

    # Tunings sobre CAL con E2: book_alpha, singleton_beta, phase_scales
    def cal_probs(**kw):
        return (cal, C.stack_probs(cal, engine, prefs, w24, extended=True, **kw))

    # book_alpha: media p en book de cal
    book_grid = {}
    for alpha in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        book_grid[alpha] = mean_p_subset(cal_probs(book_alpha=alpha), "book")
    best_alpha = max(book_grid, key=lambda a: book_grid[a][0] or -1)

    sing_grid = {}
    for beta in (0.0, 0.5, 1.0, 2.0, 4.0):
        sing_grid[beta] = mean_p_subset(cal_probs(singleton_beta=beta), "singleton")
    best_beta = max(sing_grid, key=lambda a: sing_grid[a][0] or -1)

    # phase scales: NLL en no-book de cal, sobre logits habit E2
    def cal_logits():
        items = []
        for game in cal:
            for rec in game:
                counts = C.book_counts(rec)
                if sum(counts.values()) >= 2 or len(rec["rows"]) < 2:
                    continue
                board = C.record_board(rec)
                moves = list(board.legal_moves)
                raw = C.catboost_raw(engine.model, rec["rows"])
                base = C.base_scores(rec, raw, engine.policy)
                X = C.extended_design(base, raw, rec, prefs)
                items.append((X @ np.array(w24), rec["chosen"], rec["phase"]))
        return items

    items = cal_logits()

    def nll(scales):
        tot = 0.0
        for logits, a, ph in items:
            p = C.softmax(logits * scales[ph])
            tot += -np.log(max(p[a], 1e-12))
        return tot / len(items)

    opt = minimize(nll, np.array([1.0, 1.0, 1.0]), method="Nelder-Mead")
    scales = [float(x) for x in opt.x]
    out["tuning_cal"] = dict(
        book_grid={str(k): v for k, v in book_grid.items()},
        best_alpha=best_alpha,
        singleton_grid={str(k): v for k, v in sing_grid.items()},
        best_beta=best_beta,
        phase_scales=scales,
        phase_nll_before=float(nll([1, 1, 1])),
        phase_nll_after=float(opt.fun),
    )

    # E3 = E2 + tunings de cal
    p3_val = C.stack_probs(
        val, engine, prefs, w24, extended=True,
        book_alpha=best_alpha, singleton_beta=best_beta,
        phase_scales=tuple(scales),
    )
    out["E3_tuned_val"] = C.evaluate(val, p3_val)

    # Tasas de comportamiento (validacion, no-book)
    out["behavior_E0"], out["piece_E0"] = behavior_rates(val, p0_val)
    out["behavior_E3"], out["piece_E3"] = behavior_rates(val, p3_val)

    # Stockfish y uniforme como referencia en validacion
    sf, uni = [], []
    for game in val:
        for rec in game:
            loss = rec["loss"]
            best = loss == loss.min()
            sf.append(float(best[rec["chosen"]] / best.sum()))
            uni.append(1.0 / len(loss))
    out["refs_val"] = dict(stockfish_d5_top1_mass=float(np.mean(sf)),
                           uniform_mean_p=float(np.mean(uni)),
                           n=sum(len(g) for g in val))

    write_json(C.OUT / "cycle1.json", out)
    for key in ("E0_active_val", "E1_refit16_val", "E2_extended_val", "E3_tuned_val"):
        g = out[key]
        print(key, "all", g["all"], "unseen", g.get("unseen"), flush=True)
        for ph in ("opening", "middle", "ending"):
            print("  ", ph, g.get(f"unseen_{ph}"), flush=True)
    print("tuning", out["tuning_cal"], flush=True)
    C.checkpoint("cycle1-done", dict(
        E0=out["E0_active_val"]["all"], E1=out["E1_refit16_val"]["all"],
        E2=out["E2_extended_val"]["all"], E3=out["E3_tuned_val"]["all"]))


if __name__ == "__main__":
    main()
