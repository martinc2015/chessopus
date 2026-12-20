"""Ciclo persistente de entrenamiento, selección anidada y simulación."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import threading
import time
import traceback
from unittest.mock import patch

import chess
import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker

from engine.habits import motifs
from engine.personal import PersonalEngine, position_key
from engine.style_features import FEATURES, phase
from history import cycles
from history.archive import atomic_write, digest, write_json
from history.orchestrator import build_zip, model_bytes, refit_layers
from . import MODELS, OUT
from .data import CACHE, arrays, cache_signature, ledger, prepare, read_games, repertoire, windows
from .evaluate import aggregate, behavior, candidate_probabilities, decompose_endings, labels, paired, report
from .model import COL, Candidate, PROFILES, calibration_matrix, fit_tree, learn_weights


def configs():
    yield "point_depth10", "Logloss", 10, 450, 90, False, False
    yield "point_position", "Logloss", 8, 320, 90, True, False
    yield "list_base", "QuerySoftMax", 8, 320, 90, False, False
    yield "list_position", "QuerySoftMax", 8, 320, 90, True, False
    yield "pair_base", "PairLogit", 8, 320, 90, False, False
    yield "pair_position", "PairLogit", 8, 320, 90, True, False
    yield "list_recent", "QuerySoftMax", 8, 320, 45, True, False
    yield "list_long", "QuerySoftMax", 8, 320, 180, True, False
    yield "list_phase", "QuerySoftMax", 8, 320, 90, True, True


def configuration(item):
    return dict(zip(("name", "loss", "depth", "iterations", "half", "rich", "specialists"), item))


@contextmanager
def single_runner():
    path = OUT / "runner.lock"
    with path.open("a+b") as fd:
        fd.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def existing(path):
    return json.loads(path.read_bytes()) if path.exists() else None


class State:
    def __init__(self, deadline, manifest):
        self.deadline = deadline
        self.path = OUT / "state.json"
        self.guard = threading.Lock()
        self.stopped = threading.Event()
        old = existing(self.path) or {}
        self.created = time.time()
        self.values = dict(old, pid=os.getpid(), started_at=old.get("started_at", self.created),
                           session_started_at=self.created, phase="preparation",
                           deadline=self.deadline, total=len(manifest["experiments"]),
                           windows=len(manifest["windows"]), errors=[])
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


def candidate_tree(root, spec, data, workers):
    paths = [root / f"{spec['name']}-{i}.cbm" for i in range(3 if spec["specialists"] else 1)]
    model_type = CatBoostClassifier if spec["loss"] == "Logloss" else CatBoostRanker
    rows, sizes, chosen, dates = (data[key] for key in ("rows", "sizes", "chosen", "dates"))
    fitted = []
    for i, path in enumerate(paths):
        tree = model_type()
        if path.is_file():
            tree.load_model(str(path))
        else:
            if i == 0:
                tree = fit_tree(spec, rows, sizes, chosen, dates, workers)
            else:
                mask = rows[:, COL["phase"]] == i
                group = mask[np.r_[0, sizes.cumsum()[:-1]]]
                tree = fit_tree(spec, rows[mask], sizes[group], chosen[group], dates[group], workers)
            temp = path.with_suffix(".temp")
            tree.save_model(str(temp))
            os.replace(temp, path)
        fitted.append(tree)
    return fitted


def legacy_records(games):
    return [[dict(r, phase=phase(chess.Board(r["fen"])), chosen=r["actual"],
                  rows=r["rows"][:, :len(FEATURES)]) for r in g["records"]] for g in games]


def chronological_control(root, tree, train, cal, book):
    path = root / "control.zip"
    if path.exists():
        return PersonalEngine(path)
    counts = defaultdict(lambda: defaultdict(int))
    played, seen = defaultdict(float), defaultdict(float)
    latest = train[-1]["date"]
    for game in train:
        weight = max(0.015, 2 ** ((game["date"] - latest) / (90 * 86400)))
        for r in game["records"]:
            fen = r["fen"]
            counts[position_key(fen)][r["options"][r["actual"]]] += 1
            moves = [chess.Move.from_uci(m) for m in r["options"]]
            for i, keys in enumerate(motifs(chess.Board(fen), moves)):
                for key in keys:
                    seen[key] += weight / len(moves)
                    if i == r["actual"]:
                        played[key] += weight
    prefs = dict(positions=counts, recent_book={k: b[1] for k, b in book.items()},
                 habits={k: math.log((played[k]+3)/(n+3)) for k, n in seen.items() if n >= .25})
    with patch.object(cycles, "PREFS", prefs):
        _, policy = refit_layers(tree, legacy_records(cal), reg=0.001)
    atomic_write(path, build_zip([model_bytes(tree)], policy))
    return PersonalEngine(path)


def engine_probs(engine, games):
    """Ruta de producción con cálculos tácticos precalculados y rasgos auditados."""
    output = []
    for game in games:
        for r in game["records"]:
            board = chess.Board(r["fen"])
            last = chess.Move.from_uci(r["prev"]) if r["prev"] else None
            with patch("engine.personal.candidates", return_value=r["rows"][:, :len(FEATURES)]), patch(
                "engine.personal.tactical_values", return_value=r["tactical"]), patch(
                "engine.probe.losses", return_value=r["loss"]):
                _, p, _ = engine.probabilities(board, previous=last)
            output.append(p)
    return output


def gate(metrics, control):
    m, c = metrics["all"], control["all"]
    return (m["top1"] >= c["top1"] + .005 and m["mean_p"] >= c["mean_p"] + .001
            and all(metrics[phase]["mean_p"] >= control[phase]["mean_p"] - .01
                    for phase in ("unseen_opening", "unseen_middle", "unseen_ending")
                    if phase in metrics and phase in control))


def close_fold(root, fold, selected, control, book, outer, state):
    destination = root / "outer.json"
    data = arrays(outer, tactical=True)
    if destination.exists():
        recorded = existing(destination)
        if recorded["selected"] != selected["name"]:
            raise ValueError("La selección externa congelada no coincide")
        metrics = np.load(root / "paired.npz")
        return recorded, metrics["candidate"], metrics["reference"]
    state.update(phase="outer_evaluation", active_experiment=selected["name"])
    control_p = engine_probs(control, outer)
    control_report, baseline = report(control_p, outer, data, book)
    if selected["name"] == "control":
        candidate_p = control_p
    else:
        candidate_p = candidate_probabilities(Candidate.load(selected["path"]), data)
    result, rows = report(candidate_p, outer, data, book)
    path = root / "paired.temp.npz"
    np.savez(path, candidate=rows, reference=baseline)
    os.replace(path, root / "paired.npz")
    entry = dict(fold=fold, selected=selected["name"], path=selected["path"], candidate=result,
                 control=control_report, paired=paired(rows, baseline, outer),
                 behavior=behavior(candidate_p, outer, data, book),
                 control_behavior=behavior(control_p, outer, data, book))
    if fold["index"] >= 2:
        entry["historical_stage2"], _ = report(engine_probs(PersonalEngine(MODELS["stage2"]), outer),
                                                outer, data, book)
    write_json(destination, entry)
    return entry, rows, baseline


def run_fold(fold, all_rows, workers, deadline, state):
    root = OUT / f"fold-{fold['index']}"
    root.mkdir(exist_ok=True)
    state.update(phase="training", fold=fold["index"], active_experiment="control")
    train, cal, selection = (read_games(all_rows, fold[name]) for name in ("train", "calibration", "selection"))
    train_x = arrays(train)
    cal_x, selection_x = arrays(cal, True), arrays(selection, True)
    book = repertoire(train, 90)
    baseline_buckets = list(labels(selection, book))
    first = configuration(next(configs()))
    control_tree = candidate_tree(root, first, train_x, workers)[0]
    control = chronological_control(root, control_tree, train, cal, book)
    control_report, _ = report(engine_probs(control, selection), selection, selection_x, book, baseline_buckets)
    write_json(root / "control.json", control_report)
    accepted = []
    errors = []
    completed = 0
    for item in configs():
        spec = configuration(item)
        config_name = spec["name"]
        pending = [profile for profile in PROFILES if not (root / f"{config_name}.{profile}.json").exists()]
        trees, candidate = None, None
        if pending and time.time() < deadline:
            state.update(phase="training", active_experiment=config_name,
                         next_experiments=[f"{config_name}.{p}" for p in pending])
            trees = candidate_tree(root, spec, train_x, workers)
            local_book = book if spec["half"] == 90 else repertoire(train, spec["half"])
            candidate = Candidate(trees, spec, {}, np.zeros(1), local_book)
            raw_cal, raw_selection = candidate.raw(cal_x["rows"]), candidate.raw(selection_x["rows"])
        for profile_name, profile in PROFILES.items():
            name = f"{config_name}.{profile_name}"
            record_path = root / f"{name}.json"
            record = existing(record_path)
            if record is None:
                if time.time() >= deadline:
                    return None
                try:
                    state.update(phase="calibration", active_experiment=name)
                    matrix, moments = calibration_matrix(raw_cal, cal_x["rows"], cal_x["sizes"], profile,
                                                          cal_x["loss"], cal_x["tactical"])
                    candidate.profile = profile
                    candidate.weights = learn_weights(matrix, cal_x["sizes"], cal_x["chosen"],
                                                      moments, profile["moments"])
                    probabilities = candidate_probabilities(candidate, selection_x, raw_selection)
                    metrics, _ = report(probabilities, selection, selection_x, book, baseline_buckets)
                    path = root / f"{name}.opus"
                    fits = gate(metrics, control_report)
                    # Conserva también el mejor por representación para simulación comparativa.
                    if fits or profile_name in ("stockfish", "behavior"):
                        candidate.save(path)
                    record = dict(name=name, metrics=metrics, accepted=fits,
                                  path=str(path) if path.exists() else None, completed_at=time.time(),
                                  fold=fold["index"], hypothesis=dict(**spec, profile=profile))
                    write_json(record_path, record)
                    print(f"fold={fold['index']} {name} top1={metrics['all']['top1']:.5f}"
                          f" mean_p={metrics['all']['mean_p']:.5f} accepted={fits}", flush=True)
                except Exception as exc:
                    error = dict(name=name, error=str(exc), traceback=traceback.format_exc())
                    errors.append(error)
                    write_json(root / f"{name}.error.json", error)
                    print(error["traceback"], flush=True)
                    continue
            completed += 1
            if record["accepted"]:
                accepted.append(record)
            best = max(accepted, key=rank) if accepted else dict(
                name="control", metrics=control_report, path=str(root / "control.zip"))
            state.update(completed_in_fold=completed, accepted_in_fold=len(accepted),
                         best_name=best["name"], best_metrics=best["metrics"], errors=errors)
    if errors:
        raise RuntimeError(f"{len(errors)} experimentos pendientes de reintento. Ver checkpoints .error.json")
    selected = max(accepted, key=rank) if accepted else dict(
        name="control", path=str(root / "control.zip"))
    return close_fold(root, fold, selected, control, book, read_games(all_rows, fold["outer"]), state)


def rank(record):
    scores = record["metrics"]["all"]
    return scores["top1"], scores["mean_p"], -scores["log_loss"]


def run(args):
    rows = ledger()
    folds = list(windows(rows))
    manifest = dict(windows=folds, games=[dict(id=r[0], utc=r[1], own=r[2]) for r in rows],
        experiments=[f"{item[0]}.{profile}" for item in configs() for profile in PROFILES],
        sources=cache_signature(), profiles=PROFILES)
    manifest_path = OUT / "protocol.json"
    if manifest_path.exists() and existing(manifest_path) != manifest:
        raise ValueError("El protocolo congelado cambió")
    write_json(manifest_path, manifest)
    deadline = time.time() + args.budget_hours * 3600
    state = State(deadline, manifest)
    state.start()
    try:
        state.update(games_target=args.games)
        cache_provenance = OUT / "cache-provenance.json"
        if cache_provenance.exists() and existing(cache_provenance) != manifest["sources"]:
            raise ValueError("La caché fue generada con otro conjunto de rasgos")
        write_json(cache_provenance, manifest["sources"])
        if any(not (CACHE / f"{r[0]}.pkl").exists() for r in rows):
            prepare(rows, folds, args.workers,
                    lambda n, total: state.update(extracted=n, extraction_target=total))
        state.update(phase="audit_analysis", extracted=len(rows), extraction_target=len(rows))
        history = existing(OUT / "audit-simulation.json")
        endings = decompose_endings(read_games(rows, [len(rows)-130, len(rows)]), history["selfplay_endings"])
        write_json(OUT / "endgame-decomposition.json", endings)
        reports, candidates, controls, games = [], [], [], []
        for fold in folds:
            result = run_fold(fold, rows, args.workers, deadline, state)
            if result is None:
                state.update(phase="budget_elapsed")
                return
            outer, current, reference = result
            reports.append(outer)
            candidates.append(current)
            controls.append(reference)
            games.extend(read_games(rows, fold["outer"]))
        current, reference = np.concatenate(candidates), np.concatenate(controls)
        uncertainty = paired(current, reference, games)
        passed = (uncertainty["top1"]["delta"] >= .01 and uncertainty["top1"]["ci95"][0] > 0
                  and uncertainty["mean_p"]["ci95"][0] > 0 and uncertainty["log_loss"]["delta"] <= 0
                  and all(f["candidate"][p]["mean_p"] >= f["control"][p]["mean_p"] - .01
                          for f in reports for p in ("unseen_opening", "unseen_middle", "unseen_ending")
                          if p in f["candidate"]))
        write_json(OUT / "evaluation.json", dict(candidate=aggregate(current), control=aggregate(reference),
            paired=uncertainty, passed_historical_gate=passed, outer_folds=[f["fold"] for f in reports],
            choices=[f["selected"] for f in reports], independent_new_games=0, release="stage2"))
        if args.games:
            run_simulations(reports, args, state, deadline)
        else:
            state.update(phase="experiments_done")
    except BaseException as exc:
        state.update(phase="interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                     last_error=dict(error=repr(exc), traceback=traceback.format_exc()))
        raise
    finally:
        state.finish()


def run_simulations(reports, args, state, deadline):
    from . import simulation

    final_root = OUT / "fold-3"
    entries = [existing(p) for p in final_root.glob("*.json") if "." in p.stem and ".error." not in p.name]
    best = {}
    for entry in sorted((e for e in entries if e and e.get("path")), key=rank, reverse=True):
        best.setdefault(entry["hypothesis"]["loss"], entry)
    control = args.games // 5
    remaining = args.games - control
    candidates = list(best.values())
    if not candidates:
        candidates = [dict(name=reports[-1]["selected"], path=reports[-1]["path"])]
    for index, entry in enumerate(candidates):
        n = remaining // len(candidates) + (index < remaining % len(candidates))
        if time.time() >= deadline:
            break
        state.update(phase="simulation", active_experiment=entry["name"])
        simulation.run("candidate-" + entry["name"], Path(entry["path"]), n,
            args.sim_workers, deadline, lambda s: state.update(simulation=s))
        simulation.summary()
    control_status = existing(OUT / "simulation-state.json") or {}
    if control_status.get("completed", 0) < control:
        simulation.run("stage2-control", MODELS["stage2"], control, args.sim_workers,
            deadline, lambda s: state.update(simulation=s))
        simulation.summary()
    with __import__("sqlite3").connect(simulation.FILE) as db:
        n = db.execute("SELECT count(*) FROM games").fetchone()[0]
    state.update(phase="done" if n >= args.games else "simulation_pending", simulations_total=n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-hours", type=float, default=7)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--sim-workers", type=int, default=12)
    parser.add_argument("--games", type=int, default=20000)
    args = parser.parse_args()
    if args.workers < 1 or args.sim_workers < 1 or args.budget_hours <= 0 or args.games < 0:
        parser.error("Presupuesto y número de procesos inválidos")
    with single_runner():
        run(args)


if __name__ == "__main__":
    main()
