"""Orquestador persistente de etapa 4: calibracion igualada con capa de habitos.

Diseno congelado en ``protocol.json`` de style-v6 antes del primer experimento:

- Mismas tres ventanas retrospectivas de la etapa 3 y arboles CatBoost ya
  entrenados por fold (solo con el prefijo de cada ventana). No se reutilizan
  resultados de seleccion de la etapa 3: cada candidato se recalibra aqui.
- Control y candidatos comparten la pila de produccion: calibracion de perfil
  (``learn_weights``) + capa de habitos con el objetivo de produccion
  (log-loss - top1_w*mean_p + momentos). Primario ``top1_w=4``; ``w=8`` es
  una variante secundaria exploratoria que no interviene en la promocion.
- Puerta interna identica a la etapa 3, aplicada sobre la receta primaria.
  El ganador externo retrospectivo se decide solo entre los aceptados w=4
  (o el control cronologico si ninguno acepta).
- Las 4 partidas nuevas del 13-12-2026 quedan fuera (holdout independiente).
- Pilotos separados (recuperacion sobre el ganador y red neuronal con la
  misma capa de habitos) no intervienen en el ganador externo.
"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import time
import traceback

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker

from engine.personal import PersonalEngine, position_key
from history.archive import digest, write_json
from history.stage3.habitlayer import habit_prefs
from history.stage3.model import Candidate, PROFILES, calibration_matrix, learn_weights
from history.stage3.run import chronological_control, configs, configuration, engine_probs, gate, rank
from . import OUT, OUT5
from .habit import HabitCandidate, assemble, components, fit_weights
from history.stage3.data import arrays, cache_signature, ledger, read_games, repertoire, windows
from history.stage3.evaluate import aggregate, behavior, labels, paired, report

PRIMARY_W = 4
SECONDARY_W = 8
TOP1_W_VALUES = (PRIMARY_W, SECONDARY_W)


def existing(path):
    return json.loads(path.read_bytes()) if path.exists() else None


@contextmanager
def single_runner():
    path = OUT / "runner.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fd:
        fd.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class State:
    def __init__(self, deadline, total):
        self.deadline = deadline
        self.path = OUT / "state.json"
        self.guard = threading.Lock()
        self.stopped = threading.Event()
        old = existing(self.path) or {}
        self.created = time.time()
        self.values = dict(old, pid=os.getpid(), started_at=old.get("started_at", self.created),
                           session_started_at=self.created, phase="preparation",
                           deadline=self.deadline, total=total, errors=[], last_error=None)
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)

    def start(self):
        self.thread.start()

    def heartbeat(self):
        while not self.stopped.is_set():
            try:
                self.update()
            except OSError as exc:
                print(f"No se pudo escribir el heartbeat: {exc}", flush=True)
            self.stopped.wait(5)

    def update(self, **change):
        with self.guard:
            self.values.update(change, updated_at=time.time())
            write_json(self.path, self.values)

    def finish(self):
        self.stopped.set()
        self.thread.join()


def load_trees(root3, spec):
    model_type = CatBoostClassifier if spec["loss"] == "Logloss" else CatBoostRanker
    trees = []
    for i in range(3 if spec["specialists"] else 1):
        tree = model_type()
        tree.load_model(str(root3 / f"{spec['name']}-{i}.cbm"))
        trees.append(tree)
    return trees


def base_weights_for(root3, spec, profile_name, profile, cal, book):
    """Pesos de la calibracion de perfil: reutiliza el .opus de etapa 3 si existe."""
    saved = root3 / f"{spec['name']}.{profile_name}.opus"
    if saved.exists():
        return Candidate.load(saved).weights
    matrix, moments = calibration_matrix(cal["raw"], cal["rows"], cal["sizes"], profile,
                                         cal["loss"], cal["tactical"])
    return learn_weights(matrix, cal["sizes"], cal["chosen"], moments, profile["moments"])


def probs_for(comp_blocks, data, trees, spec, profile, base_w, habit_w, book):
    candidate = Candidate(trees, spec, profile, base_w, book)
    raw = candidate.raw(data["rows"])
    matrix, _ = calibration_matrix(raw, data["rows"], data["sizes"], profile,
                                   data["loss"], data["tactical"])
    base_split = np.split(matrix @ base_w, np.cumsum(data["sizes"])[:-1])
    raw_split = np.split(raw, np.cumsum(data["sizes"])[:-1])
    blocks = assemble(comp_blocks, base_split, raw_split)
    return [candidate.mix_book(block @ habit_w, key, record["options"])
            for block, key, record in zip(blocks, data["keys"], data["records"])]


def logloss_of(probabilities, chosen):
    return float(np.mean([-np.log(max(1e-12, p[int(j)])) for p, j in zip(probabilities, chosen)]))


def close_outer(root6, fold, winner, control_engine, outer_games, prefs, book90, suffix=""):
    """Externo retrospectivo para un ganador (primario o secundario exploratorio)."""
    destination = root6 / f"outer{suffix}.json"
    paired_path = root6 / f"outer{suffix}-paired.npz"
    data = arrays(outer_games, True)
    if destination.exists():
        recorded = existing(destination)
        bundle = np.load(paired_path)
        return recorded, bundle["candidate"], bundle["reference"]
    root3 = OUT5 / f"fold-{fold['index']}"
    comp = components(data, prefs)
    control_p = engine_probs(control_engine, outer_games)
    control_report, ctrl_rows = report(control_p, outer_games, data, book90)
    if winner["name"] == "control":
        cand_p, cand_rows = control_p, ctrl_rows
        path_value = str(root6 / "control.zip")
    else:
        spec = configuration(next(i for i in configs() if i[0] == winner["config"]))
        profile = PROFILES[winner["profile"]]
        trees = load_trees(root3, spec)
        book = repertoire(read_games(ledger_rows_cache, fold["train"]), spec["half"]) if spec["half"] != 90 else book90
        cand_p = probs_for(comp, data, trees, spec, profile,
                           np.asarray(winner["base_weights"], dtype=float),
                           np.asarray(winner["habit_weights"], dtype=float), book)
        result, cand_rows = report(cand_p, outer_games, data, book90)
        path_value = winner.get("path")
    result, cand_rows = report(cand_p, outer_games, data, book90) if winner["name"] == "control" else (result, cand_rows)
    temp = root6 / f"outer{suffix}-paired.temp.npz"
    np.savez(temp, candidate=cand_rows, reference=ctrl_rows)
    os.replace(temp, paired_path)
    entry = dict(fold=fold, selected=winner["name"], top1_w=winner.get("top1_w"),
                 path=path_value, candidate=result, control=control_report,
                 paired=paired(cand_rows, ctrl_rows, outer_games),
                 behavior=behavior(cand_p, outer_games, data, book90),
                 control_behavior=behavior(control_p, outer_games, data, book90),
                 scope="outer_retrospective")
    write_json(destination, entry)
    return entry, cand_rows, ctrl_rows


ledger_rows_cache = None


def retrieval_pilot(fold, winner, root6, control_report):
    from history.stage3.retrieval import Index
    rows = ledger_rows_cache
    train = read_games(rows, fold["train"])
    cal_games, sel_games = read_games(rows, fold["calibration"]), read_games(rows, fold["selection"])
    cal, sel = arrays(cal_games, True), arrays(sel_games, True)
    book90 = repertoire(train, 90)
    prefs = habit_prefs(train)
    spec = configuration(next(i for i in configs() if i[0] == winner["config"]))
    profile = PROFILES[winner["profile"]]
    trees = load_trees(OUT5 / f"fold-{fold['index']}", spec)
    book = repertoire(train, spec["half"]) if spec["half"] != 90 else book90
    base_w = np.asarray(winner["base_weights"], dtype=float)
    habit_w = np.asarray(winner["habit_weights"], dtype=float)
    base_cal = probs_for(components(cal, prefs), cal, trees, spec, profile, base_w, habit_w, book)
    base_sel = probs_for(components(sel, prefs), sel, trees, spec, profile, base_w, habit_w, book)
    index = Index(train)

    def patterns(data_games, data):
        out = []
        for record in data["records"]:
            if position_key(record["fen"]) in book90 or len(record["options"]) <= 1:
                out.append([None, None])
            else:
                sims, _ = index.probabilities(record, counts=(24, 72))
                out.append([s if s.any() else None for s in sims])
        return out

    q_cal, q_sel = patterns(cal_games, cal), patterns(sel_games, sel)
    attempts = []
    best = None
    for j, neighbors in enumerate((24, 72)):
        for mixw in (0.04, 0.08, 0.15):
            p_cal = [(1 - mixw) * p + mixw * q[j] if q[j] is not None else p
                     for p, q in zip(base_cal, q_cal)]
            ll = logloss_of(p_cal, cal["chosen"])
            p_sel = [(1 - mixw) * p + mixw * q[j] if q[j] is not None else p
                     for p, q in zip(base_sel, q_sel)]
            metrics, _ = report(p_sel, sel_games, sel, book90)
            attempts.append(dict(neighbors=neighbors, weight=mixw, calibration_logloss=ll,
                                 selection_all=metrics["all"],
                                 supported=sum(q[j] is not None for q in q_sel)))
            if best is None or ll < best[0]:
                best = (ll, attempts[-1])
    result = dict(fold=fold, scope="selection_only_exploratory", base=winner["name"],
                  selected=best[1], attempts=attempts,
                  control_selection=control_report["all"])
    write_json(root6 / "pilot-retrieval-habit.json", result)
    return result


def neural_pilot(fold, root6, control_report):
    from history.stage3.neural import fit as neural_fit
    rows = ledger_rows_cache
    train = read_games(rows, fold["train"])
    cal_games, sel_games = read_games(rows, fold["calibration"]), read_games(rows, fold["selection"])
    cal, sel = arrays(cal_games, True), arrays(sel_games, True)
    book90 = repertoire(train, 90)
    prefs = habit_prefs(train)
    network = neural_fit(arrays(train), 48, 90)
    raw_cal, raw_sel = network.predict(cal["rows"]), network.predict(sel["rows"])
    profile = PROFILES["behavior"]
    matrix, moments = calibration_matrix(raw_cal, cal["rows"], cal["sizes"], profile,
                                         cal["loss"], cal["tactical"])
    base_w = learn_weights(matrix, cal["sizes"], cal["chosen"], moments, profile["moments"])
    comp_cal, comp_sel = components(cal, prefs), components(sel, prefs)
    keep = [book90.get(position_key(r["fen"]), [0])[0] == 0 and len(r["options"]) >= 2
            for r in cal["records"]]
    blocks_cal = assemble(comp_cal, np.split(matrix @ base_w, np.cumsum(cal["sizes"])[:-1]),
                          np.split(raw_cal, np.cumsum(cal["sizes"])[:-1]))
    habit_w = fit_weights(blocks_cal, cal["chosen"], [c["loss"] for c in comp_cal], keep, top1_w=PRIMARY_W)
    candidate = Candidate([network], {"rich": True}, profile, base_w, book90)
    matrix_sel, _ = calibration_matrix(raw_sel, sel["rows"], sel["sizes"], profile,
                                       sel["loss"], sel["tactical"])
    blocks_sel = assemble(comp_sel, np.split(matrix_sel @ base_w, np.cumsum(sel["sizes"])[:-1]),
                          np.split(raw_sel, np.cumsum(sel["sizes"])[:-1]))
    probs = [candidate.mix_book(block @ habit_w, key, record["options"])
             for block, key, record in zip(blocks_sel, sel["keys"], sel["records"])]
    metrics, _ = report(probs, sel_games, sel, book90)
    result = dict(attempt=dict(candidate="neural48.behavior+habit", top1_w=PRIMARY_W,
                               selection_all=metrics["all"], gate=gate(metrics, control_report)),
                  control_selection=control_report["all"], scope="selection_only_exploratory")
    write_json(root6 / "pilot-neural-habit.json", result)
    return result


def run_fold(fold, all_rows, args, deadline, state):
    global ledger_rows_cache
    ledger_rows_cache = all_rows
    root6 = OUT / f"fold-{fold['index']}"
    root3 = OUT5 / f"fold-{fold['index']}"
    root6.mkdir(parents=True, exist_ok=True)
    train, cal_games, selection = (read_games(all_rows, fold[k]) for k in ("train", "calibration", "selection"))
    cal, sel = arrays(cal_games, True), arrays(selection, True)
    book90 = repertoire(train, 90)
    books = {90: book90}
    buckets_sel = list(labels(selection, book90))
    state.update(phase="training", fold=fold["index"], active_experiment="control")
    control_tree = load_trees(root3, configuration(next(configs())))[0]
    control_engine = chronological_control(root6, control_tree, train, cal_games, book90)
    control_report, _ = report(engine_probs(control_engine, selection), selection, sel, book90, buckets_sel)
    write_json(root6 / "control.json", control_report)
    prefs = habit_prefs(train)
    comp_cal, comp_sel = components(cal, prefs), components(sel, prefs)
    cal_losses = [c["loss"] for c in comp_cal]
    keep_cal = [book90.get(position_key(r["fen"]), [0])[0] == 0 and len(r["options"]) >= 2
                for r in cal["records"]]
    accepted = {PRIMARY_W: [], SECONDARY_W: []}
    winners = {}
    completed_primary = 0
    errors = []
    specs = [configuration(c) for c in configs()]
    if args.limit_configs:
        specs = specs[:args.limit_configs]
    for spec in specs:
        trees = load_trees(root3, spec)
        if spec["half"] not in books:
            books[spec["half"]] = repertoire(train, spec["half"])
        book = books[spec["half"]]
        probe = Candidate(trees, spec, {}, np.zeros(1), book)
        raw_cal = probe.raw(cal["rows"])
        raw_sel = probe.raw(sel["rows"])
        raw_cal_split = np.split(raw_cal, np.cumsum(cal["sizes"])[:-1])
        raw_sel_split = np.split(raw_sel, np.cumsum(sel["sizes"])[:-1])
        cal_for_weights = dict(cal, raw=raw_cal)
        for profile_name, profile in PROFILES.items():
            base_w = base_weights_for(root3, spec, profile_name, profile, cal_for_weights, book)
            matrix_cal, _ = calibration_matrix(raw_cal, cal["rows"], cal["sizes"], profile,
                                               cal["loss"], cal["tactical"])
            base_cal_split = np.split(matrix_cal @ base_w, np.cumsum(cal["sizes"])[:-1])
            matrix_sel, _ = calibration_matrix(raw_sel, sel["rows"], sel["sizes"], profile,
                                               sel["loss"], sel["tactical"])
            base_sel_split = np.split(matrix_sel @ base_w, np.cumsum(sel["sizes"])[:-1])
            mix_candidate = Candidate(trees, spec, profile, base_w, book)
            for w in TOP1_W_VALUES:
                name = f"{spec['name']}.{profile_name}"
                record_path = root6 / f"{name}.w{w}.json"
                record = existing(record_path)
                if record is None:
                    if time.time() >= deadline:
                        return None
                    try:
                        state.update(phase="training", fold=fold["index"],
                                     active_experiment=f"{name}.w{w}")
                        blocks_cal = assemble(comp_cal, base_cal_split, raw_cal_split)
                        habit_w = fit_weights(blocks_cal, cal["chosen"], cal_losses, keep_cal, top1_w=w)
                        blocks_sel = assemble(comp_sel, base_sel_split, raw_sel_split)
                        probs = [mix_candidate.mix_book(block @ habit_w, key, record_["options"])
                                 for block, key, record_ in zip(blocks_sel, sel["keys"], sel["records"])]
                        metrics, _ = report(probs, selection, sel, book90, buckets_sel)
                        fits = gate(metrics, control_report)
                        bundle_path = root6 / f"{name}.w{w}.habit.zip"
                        if fits:
                            HabitCandidate(trees, spec, profile, base_w, habit_w, book,
                                           prefs, name, w).save(bundle_path)
                        record = dict(name=name, config=spec["name"], profile=profile_name, top1_w=w,
                                      metrics=metrics, accepted=fits,
                                      path=str(bundle_path) if fits else None,
                                      completed_at=time.time(), fold=fold["index"],
                                      base_weights=base_w.tolist(), habit_weights=habit_w.tolist(),
                                      hypothesis=dict(**spec, profile=profile, top1_w=w))
                        write_json(record_path, record)
                        print(f"fold={fold['index']} {name}.w{w} top1={metrics['all']['top1']:.5f} "
                              f"mean_p={metrics['all']['mean_p']:.5f} accepted={fits}", flush=True)
                    except Exception as exc:
                        error = dict(name=f"{name}.w{w}", error=str(exc), traceback=traceback.format_exc())
                        errors.append(error)
                        write_json(root6 / f"{name}.w{w}.error.json", error)
                        print(error["traceback"], flush=True)
                        continue
                if w == PRIMARY_W:
                    completed_primary += 1
                if record["accepted"]:
                    accepted[w].append(record)
                best_primary = max(accepted[PRIMARY_W], key=rank) if accepted[PRIMARY_W] else dict(
                    name="control", metrics=control_report)
                state.update(completed_in_fold=completed_primary,
                             accepted_in_fold=len(accepted[PRIMARY_W]),
                             best_name=best_primary["name"],
                             best_metrics=best_primary["metrics"], errors=errors)
    if args.limit_configs:
        state.update(phase="partial_smoke")
        return ("partial", {w: accepted[w] for w in accepted})
    if errors:
        raise RuntimeError(f"{len(errors)} experimentos pendientes de reintento. Ver checkpoints .error.json")
    for w in TOP1_W_VALUES:
        if accepted[w]:
            winners[w] = max(accepted[w], key=rank)
    winner_primary = winners.get(PRIMARY_W, dict(name="control", config="point_depth10",
                                                 profile="stockfish", top1_w=PRIMARY_W))
    state.update(phase="outer_evaluation", fold=fold["index"],
                 active_experiment=f"{winner_primary['name']}.w{PRIMARY_W}")
    outer_entry, cand_rows, ctrl_rows = close_outer(root6, fold, winner_primary, control_engine,
                                                    read_games(all_rows, fold["outer"]), prefs, book90)
    if SECONDARY_W in winners:
        close_outer(root6, fold, winners[SECONDARY_W], control_engine,
                    read_games(all_rows, fold["outer"]), prefs, book90, suffix="-w8")
    if not args.skip_pilots:
        if winner_primary["name"] != "control" and not (root6 / "pilot-retrieval-habit.json").exists():
            try:
                retrieval_pilot(fold, winner_primary, root6, control_report)
            except Exception:
                traceback.print_exc()
        if not (root6 / "pilot-neural-habit.json").exists():
            try:
                neural_pilot(fold, root6, control_report)
            except Exception:
                traceback.print_exc()
    winners["primary_control_report"] = control_report
    return outer_entry, cand_rows, ctrl_rows


def run(args):
    global ledger_rows_cache
    rows = ledger()
    ledger_rows_cache = rows
    folds = list(windows(rows))
    holdout = existing(OUT5 / "holdout-recheck-2026-12-13.json") or {}
    experiments = [f"{c[0]}.{p}.w{w}" for c in configs() for p in PROFILES for w in TOP1_W_VALUES]
    manifest = dict(stage=4, windows=folds,
        games=[dict(id=r[0], utc=r[1], own=r[2]) for r in rows],
        experiments=experiments, primary_top1_w=PRIMARY_W, secondary_top1_w=SECONDARY_W,
        gate=dict(top1=0.005, mean_p=0.001, phase_mean_p=-0.01),
        sources={**cache_signature(),
                 "compat.py": digest((Path(__file__).resolve().parents[1] / "stage3/compat.py").read_bytes()),
                 "habit_objective": "loglik - top1_w*mean_p + 30*moments + 0.012*ridge"},
        profiles=PROFILES, sim_games=args.games,
        holdout_new_games=holdout.get("new_games", []),
        note="Los pesos de calibracion y habitos quedan en cada record JSON; el codigo del "
             "orquestador no forma parte de la firma para permitir correcciones sin invalidar checkpoints.")
    manifest_path = OUT / "protocol.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists() and existing(manifest_path) != manifest:
        raise ValueError("El protocolo de etapa 4 cambió")
    write_json(manifest_path, manifest)
    deadline = time.time() + args.budget_hours * 3600
    primary_total = len([e for e in experiments if e.endswith(f".w{PRIMARY_W}")])
    state = State(deadline, primary_total)
    state.start()
    try:
        state.update(games_target=args.games)
        reports, candidates, controls, games = [], [], [], []
        partial = False
        for fold in folds:
            if args.only_fold and fold["index"] != args.only_fold:
                # Requiere el externo cacheado para la evaluacion agregada.
                root6 = OUT / f"fold-{fold['index']}"
                outer = existing(root6 / "outer.json")
                if outer is None:
                    continue
                bundle = np.load(root6 / "outer-paired.npz")
                reports.append(outer); candidates.append(bundle["candidate"]); controls.append(bundle["reference"])
                games.extend(read_games(rows, fold["outer"]))
                continue
            result = run_fold(fold, rows, args, deadline, state)
            if result is None:
                state.update(phase="budget_elapsed")
                return
            if result[0] == "partial":
                partial = True
                break
            outer, current, reference = result
            reports.append(outer); candidates.append(current); controls.append(reference)
            games.extend(read_games(rows, fold["outer"]))
            try:
                from .report import render
                render()
            except Exception:
                traceback.print_exc()
        if partial or args.only_fold:
            state.update(phase="partial_smoke" if partial else "experiments_done")
            return
        current, reference = np.concatenate(candidates), np.concatenate(controls)
        uncertainty = paired(current, reference, games)
        passed = (uncertainty["top1"]["delta"] >= .01 and uncertainty["top1"]["ci95"][0] > 0
                  and uncertainty["mean_p"]["ci95"][0] > 0 and uncertainty["log_loss"]["delta"] <= 0
                  and all(f["candidate"][p]["mean_p"] >= f["control"][p]["mean_p"] - .01
                          for f in reports for p in ("unseen_opening", "unseen_middle", "unseen_ending")
                          if p in f["candidate"]))
        write_json(OUT / "evaluation.json", dict(stage=4, candidate=aggregate(current),
            control=aggregate(reference), paired=uncertainty, passed_historical_gate=passed,
            outer_folds=[f["fold"] for f in reports], choices=[f["selected"] for f in reports],
            independent_new_games=0, release="stage2", scope="outer_retrospective"))
        if args.skip_sims or not args.games:
            state.update(phase="experiments_done")
            return
        run_simulations(reports, args, state, deadline)
    except BaseException as exc:
        state.update(phase="interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                     last_error=dict(error=repr(exc), traceback=traceback.format_exc()))
        raise
    finally:
        state.finish()
        try:
            from .report import render
            render()
        except Exception:
            pass


def run_simulations(reports, args, state, deadline):
    from . import simulate

    last = reports[-1]
    model = Path(last["path"]) if last.get("path") else OUT / "fold-3/control.zip"
    name = "stage4-fold3-winner"
    for attempt in range(1, 5):
        try:
            simulate.run_batch(name, model, args.games, args.sim_workers, deadline,
                               lambda s: state.update(simulation=s))
            break
        except Exception:
            traceback.print_exc()
            if attempt == 4:
                raise
            time.sleep(10)
    try:
        simulate.summary()
    except Exception:
        traceback.print_exc()
    import sqlite3
    with sqlite3.connect(simulate.FILE) as db:
        simulate.schema(db)
        n = db.execute("SELECT count(*) FROM games WHERE run=?", (name,)).fetchone()[0]
    state.update(phase="done" if n >= args.games else "simulation_pending",
                 simulations_total=n, simulated_model=str(model))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-hours", type=float, default=10)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--sim-workers", type=int, default=12)
    parser.add_argument("--games", type=int, default=20000)
    parser.add_argument("--only-fold", type=int, default=0)
    parser.add_argument("--limit-configs", type=int, default=0)
    parser.add_argument("--skip-sims", action="store_true")
    parser.add_argument("--skip-pilots", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.sim_workers < 1 or args.budget_hours <= 0 or args.games < 0:
        parser.error("Presupuesto y número de procesos inválidos")
    with single_runner():
        run(args)


if __name__ == "__main__":
    main()
