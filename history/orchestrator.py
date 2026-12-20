"""Orquestador persistente de la etapa 2 (style-v4).

Ejecuta ciclos autonomos: hipotesis -> ajuste solo en calibracion ->
evaluacion en validacion (90 partidas reservadas) -> aceptacion/reversion ->
mini-simulaciones -> checkpoint. Al terminar los experimentos, corre la
simulacion masiva reanudable (10.000 partidas) con el mejor modelo, confirma
en el fold-C intocado (40 partidas) y solo entonces promueve el modelo.

Estado en data/nk_martin/style-v4/state.json y bitacora en experiments.jsonl.
Reanudar: volver a ejecutar el modulo; salta lo ya registrado en disco.
Nunca entrena con partidas simuladas ni con validacion/fold-C.
"""

import argparse
import copy
import io
import json
import os
import pickle
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize

from engine.personal import PersonalEngine
from engine.style_features import FEATURES
from . import cycles as C
from .archive import atomic_write, digest, write_json
from .dataset import prepare, load_group
from .importer import ROOT

OUT4 = ROOT / "style-v4"
STATE = OUT4 / "state.json"
EXPLOG = OUT4 / "experiments.jsonl"
CAND = OUT4 / "candidates"
SIMDIR = OUT4 / "sim"
V3 = C.OUT / "final.zip"
V2BACKUP = OUT4.parent / "style-v3" / "backups" / "active-cd2d7d865851.zip"
V1 = ROOT / "clone.zip"
WORKERS = 12


def load_records(group, ids):
    return [
        pickle.loads((C.CACHE / f"{group}_v2" / (i + ".pkl")).read_bytes())
        for i in ids
    ]


def eval_engine(games, engine):
    policy = engine.policy
    return C.evaluate(
        games,
        C.stack_probs(
            games,
            engine,
            habits_policy=policy["habits"],
            habit_w=policy["habit_weights"],
            extended=len(policy["habit_weights"]) > 16,
            book_alpha=policy.get("book_alpha", 0.0),
            singleton_beta=policy.get("singleton_beta", 1.0),
            phase_scales=tuple(policy.get("phase_scales", (1.0, 1.0, 1.0))),
        ),
    )


def accepted(metrics, best):
    if metrics["all"]["mean_p"] <= best["all"]["mean_p"] + 0.0003:
        return False
    if metrics["all"]["top1"] < best["all"]["top1"] - 0.01:
        return False
    for phase in ("opening", "middle", "ending"):
        new = metrics.get(f"unseen_{phase}")
        old = best.get(f"unseen_{phase}")
        if new and old and new["mean_p"] < old["mean_p"] - 0.01:
            return False
    return True


def fit_habits_param(ns, cal, extended=True, moment_w=30.0, top1_w=4.0,
                     reg=0.012, include_singleton=False):
    recs, Xs, sizes, chosen, losses = [], [], [], [], []
    for game in cal:
        for rec in game:
            counts = C.book_counts(rec)
            if sum(counts.values()) >= 2 or len(rec["rows"]) < 2:
                continue
            if sum(counts.values()) == 1 and not include_singleton:
                continue
            board = C.record_board(rec)
            moves = list(board.legal_moves)
            raw = C.catboost_raw(ns.model, rec["rows"])
            base = C.base_scores(rec, raw, ns.policy)
            if extended:
                X = C.extended_design(base, raw, rec, ns.policy["habits"])
            else:
                from engine.habits import design

                X = design(base, raw, rec["loss"], rec["rows"], board, moves,
                           ns.policy["habits"])
            Xs.append(X); sizes.append(len(X)); chosen.append(rec["chosen"])
            losses.append(rec["loss"])
    X = np.concatenate(Xs).astype(float)
    sizes = np.array(sizes)
    ix = np.r_[0, sizes.cumsum()[:-1]]
    chosen_idx = ix + np.array(chosen)
    loss_all = np.concatenate(losses)
    style = np.column_stack(
        (loss_all >= 100, loss_all >= 200, np.minimum(loss_all, 500) / 500, X[:, 6:])
    )
    prior = np.zeros(X.shape[1]); prior[0] = 1.0

    def objective(w):
        logits = X @ w
        e = np.exp(logits - np.repeat(np.maximum.reduceat(logits, ix), sizes))
        p = e / np.repeat(np.add.reduceat(e, ix), sizes)
        gap = (p @ style) / len(sizes) - style[chosen_idx].mean(axis=0)
        return (
            -np.log(np.maximum(p[chosen_idx], 1e-50)).mean()
            - top1_w * p[chosen_idx].mean()
            + moment_w * float(gap @ gap)
            + reg * float(((w - prior) ** 2).sum())
        )

    bounds = [(0.5, 2.8), (0.05, 2.0)] + [(-2, 2)] * (X.shape[1] - 2)
    opt = minimize(objective, prior, method="L-BFGS-B", bounds=bounds)
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.tolist()


def refit_layers(model, cal, temp_override=None, **habit_kw):
    from .cycle2 import calibrate_temperature, fit_risk, fit_sampling

    temp, _ = calibrate_temperature(model, cal)
    if temp_override:
        temp = temp * temp_override
    sampling_w, _ = fit_sampling(model, cal, temp)
    risk_w, _ = fit_risk(model, cal, temp, sampling_w)
    policy = {
        "schema": 1, "features": FEATURES, "user": "nk_martin",
        "temperature": temp, "positions": C.PREFS["positions"],
        "recent_book": C.PREFS["recent_book"], "habits": C.PREFS["habits"],
        "sampling_weights": sampling_w, "risk_weights": risk_w,
        "probe": {"engine": "Stockfish 19", "depth": 5},
    }
    ns = SimpleNamespace(model=model, policy=policy)
    policy["habit_weights"] = fit_habits_param(ns, cal, **habit_kw)
    return ns, policy


def model_bytes(model):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.cbm"
        model.save_model(str(path))
        return path.read_bytes()


def build_zip(models, policy):
    buf = io.BytesIO()
    names = ["model.cbm", "model2.cbm", "model3.cbm"][: len(models)]
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, payload in zip(names, models):
            z.writestr(name, payload)
        z.writestr("policy.json", json.dumps(policy, separators=(",", ":")))
    return buf.getvalue()


class Ensemble:
    def __init__(self, models):
        self.models = models

    def predict(self, rows, prediction_type=None, thread_count=1):
        return np.mean(
            [m.predict(rows, prediction_type=prediction_type, thread_count=1)
             for m in self.models], axis=0)


class Orchestrator:
    def __init__(self, budget_hours, sim_total, max_experiments=0):
        OUT4.mkdir(parents=True, exist_ok=True)
        CAND.mkdir(parents=True, exist_ok=True)
        SIMDIR.mkdir(parents=True, exist_ok=True)
        self.budget = budget_hours * 3600
        self.sim_total = sim_total
        self.max_experiments = max_experiments
        self.state = self._load_state()
        self.cal = load_records("calibration", C.RECENT_SPLITS["calibration"])
        self.val = load_records("validation", C.RECENT_SPLITS["validation"])
        self.foldc = load_records("foldc", C.fold_c())
        self.v3 = PersonalEngine(str(V3))
        self.best_metrics = self.state.get("best_metrics") or eval_engine(self.val, self.v3)
        self.best_path = self.state.get("best_path") or str(V3)
        self.best_name = self.state.get("best_name") or "v3"

    def _load_state(self):
        if STATE.exists():
            return json.loads(STATE.read_text(encoding="utf-8"))
        return dict(started_at=time.time(), done=[], errors=[], phase="experiments",
                    sims_done=0, mini_sims=0)

    def save(self):
        self.state.update(
            best_metrics=self.best_metrics, best_path=self.best_path,
            best_name=self.best_name, updated_at=time.time(),
            elapsed_h=(time.time() - self.state["started_at"]) / 3600,
        )
        write_json(STATE, self.state)

    def elapsed(self):
        return time.time() - self.state["started_at"]

    def log(self, record):
        record["elapsed_h"] = round(self.elapsed() / 3600, 3)
        with open(EXPLOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        print(json.dumps({k: record[k] for k in record if k in
                         ("name", "mean_p", "top1", "accepted", "error")}), flush=True)
        self.save()

    # ---------- datos de entrenamiento cacheados ----------
    def train_rows(self):
        cache = OUT4 / "train-rows.npz"
        if cache.exists():
            with np.load(cache) as d:
                return d["X"], d["chosen"], d["sizes"]
        with tempfile.TemporaryDirectory(prefix="chessopus-v4-") as tmp:
            groups = prepare(ROOT, {"train": C.RECENT_SPLITS["train"]}, Path(tmp))
            X, chosen, sizes = load_group(groups["train"])
        np.savez(cache, X=X, chosen=chosen, sizes=sizes)
        return X, chosen, sizes

    def decision_weights(self, half_life_days):
        ids = C.RECENT_SPLITS["train"]
        with sqlite3.connect(ROOT / "history.sqlite3") as db:
            dates = dict(db.execute("SELECT id,end_time FROM games"))
            counts = [
                db.execute("SELECT count(*) FROM moves WHERE game_id=? AND own=1",
                           (i,)).fetchone()[0]
                for i in ids
            ]
        if half_life_days is None:
            return np.ones(sum(counts))
        last = max(dates[i] for i in ids)
        per_game = [max(0.015, 2 ** ((dates[i] - last) / (half_life_days * 86400)))
                    for i in ids]
        return np.repeat(per_game, counts)

    def retrain(self, seed=42, depth=8, lr=0.13, iterations=450, l2=3.0,
                random_strength=1.0, half_life=90, shrink_to=None):
        X, chosen, sizes = self.train_rows()
        if shrink_to is not None and X.shape[1] != len(FEATURES):
            raise ValueError("ancho inesperado")
        y = np.zeros(len(X), dtype=np.uint8)
        y[np.cumsum(sizes) - sizes + chosen] = 1
        gw = self.decision_weights(half_life)
        assert len(gw) == len(sizes)
        model = CatBoostClassifier(
            iterations=iterations, depth=depth, learning_rate=lr,
            l2_leaf_reg=l2, random_strength=random_strength,
            random_seed=seed, thread_count=WORKERS, verbose=False,
            allow_writing_files=False)
        model.fit(X, y, sample_weight=np.repeat(gw, sizes))
        if shrink_to:
            model.shrink(shrink_to)
        return model

    # ---------- experimentos ----------
    def experiment(self, exp):
        name = exp["name"]
        kind = exp["kind"]
        if kind == "habit":
            ns = SimpleNamespace(model=self.v3.model, policy=copy.deepcopy(self.v3.policy))
            kw = {k: exp[k] for k in exp if k in
                  ("extended", "moment_w", "top1_w", "reg", "include_singleton")}
            w = fit_habits_param(ns, self.cal, **kw)
            policy = copy.deepcopy(self.v3.policy)
            policy["habit_weights"] = w
            engine = SimpleNamespace(model=self.v3.model, policy=policy)
            payloads = [self._v3_model_bytes()]
            for extra in ("singleton_beta", "book_alpha", "phase_scales"):
                if extra in exp:
                    policy[extra] = exp[extra]
            return engine, policy, payloads
        if kind == "blend":
            return self._blend_experiment(exp)
        if kind == "catboost":
            model = self.retrain(**exp.get("train_kw", {}))
            ns, policy = refit_layers(model, self.cal)
            return ns, policy, [model_bytes(model)]
        if kind == "ensemble":
            models = [self.retrain(seed=s) for s in (42, 7, 123)]
            ns, policy = refit_layers(Ensemble(models), self.cal)
            return ns, policy, [model_bytes(m) for m in models]
        if kind == "temp":
            ns, policy = refit_layers(self.v3.model, self.cal,
                                      temp_override=exp["factor"])
            return ns, policy, [self._v3_model_bytes()]
        raise ValueError(kind)

    def _v3_model_bytes(self):
        with zipfile.ZipFile(V3) as z:
            return z.read("model.cbm")

    def _tune_blend(self, exp):
        from .cycle1 import mean_p_subset

        base_policy = self.v3.policy
        kw = {}
        if exp["param"] == "book_alpha":
            grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
            scores = {}
            for a in grid:
                probs = C.stack_probs(self.cal, self.v3, base_policy["habits"],
                                      base_policy["habit_weights"], extended=True,
                                      book_alpha=a)
                scores[a] = mean_p_subset((self.cal, probs), "book")[0]
            kw["book_alpha"] = max(scores, key=lambda a: scores[a] or -1)
            return kw
        if exp["param"] == "singleton_beta":
            grid = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
            scores = {}
            for b in grid:
                probs = C.stack_probs(self.cal, self.v3, base_policy["habits"],
                                      base_policy["habit_weights"], extended=True,
                                      singleton_beta=b)
                scores[b] = mean_p_subset((self.cal, probs), "singleton")[0]
            kw["singleton_beta"] = max(scores, key=lambda b: scores[b] or -1)
            return kw
        if exp["param"] == "phase_scales":
            items = []
            for game in self.cal:
                for rec in game:
                    if sum(C.book_counts(rec).values()) >= 2 or len(rec["rows"]) < 2:
                        continue
                    raw = C.catboost_raw(self.v3.model, rec["rows"])
                    base = C.base_scores(rec, raw, base_policy)
                    X = C.extended_design(base, raw, rec, base_policy["habits"])
                    items.append((X @ np.array(base_policy["habit_weights"]),
                                  rec["chosen"], rec["phase"]))

            def nll(scales):
                return float(np.mean([
                    -np.log(max(C.softmax(l * scales[p])[a], 1e-12))
                    for l, a, p in items]))

            opt = minimize(nll, np.array([1.0, 1.0, 1.0]), method="Nelder-Mead")
            kw["phase_scales"] = [float(x) for x in opt.x]
            return kw

    def _blend_experiment(self, exp):
        kw = self._tune_blend(exp)
        policy = copy.deepcopy(self.v3.policy)
        policy.update(kw)
        engine = SimpleNamespace(model=self.v3.model, policy=policy)
        return engine, policy, [self._v3_model_bytes()]

    def run_experiments(self, queue):
        for exp in queue:
            if exp["name"] in self.state["done"]:
                continue
            if self.max_experiments and len(self.state["done"]) >= (
                    self.state.get("exp_start", 0) + self.max_experiments):
                break
            if self.elapsed() > self.budget * 0.5:
                print("mitad del presupuesto: paso a simulacion", flush=True)
                break
            try:
                engine, policy, payloads = self.experiment(exp)
                metrics = eval_engine(self.val, engine)
                ok = accepted(metrics, self.best_metrics)
                record = dict(
                    name=exp["name"], kind=exp["kind"],
                    mean_p=metrics["all"]["mean_p"], top1=metrics["all"]["top1"],
                    unseen={p: metrics.get(f"unseen_{p}", {}).get("mean_p")
                            for p in ("opening", "middle", "ending")},
                    accepted=bool(ok), policy_extra={
                        k: policy.get(k) for k in
                        ("singleton_beta", "book_alpha", "phase_scales") if k in policy})
                if ok:
                    payload = build_zip(payloads, policy)
                    path = CAND / f"{exp['name']}.zip"
                    atomic_write(path, payload)
                    atomic_write(OUT4 / "best.zip", payload)
                    self.best_metrics = metrics
                    self.best_path = str(path)
                    self.best_name = exp["name"]
                    record["sha256"] = digest(payload)
                    try:
                        self.mini_sims(path)
                    except Exception as exc:
                        self.state["errors"].append(
                            dict(name=exp["name"] + ":mini_sims", error=str(exc)))
                    self.error_analysis(engine)
                self.state["done"].append(exp["name"])
                self.log(record)
            except Exception as exc:  # recuperacion: registrar y seguir
                self.state["errors"].append(dict(name=exp["name"], error=str(exc)))
                self.state["done"].append(exp["name"])
                self.log(dict(name=exp["name"], kind=exp["kind"], error=str(exc),
                              accepted=False))

    def error_analysis(self, engine):
        probs = C.stack_probs(
            self.val, engine, engine.policy["habits"],
            engine.policy["habit_weights"],
            extended=len(engine.policy["habit_weights"]) > 16,
            book_alpha=engine.policy.get("book_alpha", 0.0),
            singleton_beta=engine.policy.get("singleton_beta", 1.0),
            phase_scales=tuple(engine.policy.get("phase_scales", (1.0, 1.0, 1.0))))
        agg = {}
        from collections import defaultdict

        buckets = defaultdict(lambda: [0, 0])
        piece_names = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
        for game, pg in zip(self.val, probs):
            for rec, (p, kind) in zip(game, pg):
                wrong = int(p.argmax() != rec["chosen"])
                phase = ("opening", "middle", "ending")[rec["phase"]]
                piece = piece_names[int(rec["rows"][rec["chosen"], 5])]
                loss_bucket = "loss>=200" if rec["loss"][rec["chosen"]] >= 200 else "loss<200"
                for key in (status := f"phase:{phase}", f"kind:{kind}",
                            f"piece:{piece}", loss_bucket):
                    buckets[key][0] += wrong
                    buckets[key][1] += 1
        out = {k: dict(wrong=v[0], n=v[1], rate=v[0] / v[1])
               for k, v in sorted(buckets.items())}
        write_json(OUT4 / "error-analysis.json", out)
        self.state["error_analysis"] = out

    # ---------- simulaciones ----------
    def mini_sims(self, candidate_path, n=24):
        from . import simulate as SIM

        tasks = []
        for i in range(n // 2):
            tasks.append((dict(task=900000 + i, kind="selfplay", seed=50000 + i),
                          str(candidate_path), str(candidate_path), "mini_self"))
        for i in range(n // 2):
            if i % 2 == 0:
                tasks.append((dict(task=901000 + i, kind="vs_v3", seed=51000 + i),
                              str(candidate_path), str(V3), "mini_final_white"))
            else:
                tasks.append((dict(task=901000 + i, kind="vs_v3", seed=51000 + i),
                              str(V3), str(candidate_path), "mini_final_black"))
        path = SIMDIR / "mini.jsonl"
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures = [pool.submit(SIM.play_clone_game, *t) for t in tasks]
            results = [f.result() for f in futures]
        with open(path, "a", encoding="utf-8") as fh:
            for r in results:
                fh.write(json.dumps(r) + "\n")
        self.state["mini_sims"] = self.state.get("mini_sims", 0) + len(results)

    def sim_specs(self, total):
        tasks = []
        idx = 0

        def add(kind, n, **kw):
            nonlocal idx
            for _ in range(n):
                tasks.append(dict(task=idx, kind=kind, seed=20000 + idx, **kw))
                idx += 1

        add("selfplay", int(total * 0.4))
        add("vs_active_v2", int(total * 0.2))
        add("vs_v1", int(total * 0.1))
        rest = total - idx
        for elo, frac in ((1320, 0.27), (1500, 0.33), (1800, 0.20), (2200, 0.20)):
            add("vs_stockfish", int(rest * frac), sf_elo=elo)
        while len(tasks) < total:
            tasks.append(dict(task=len(tasks), kind="selfplay", seed=20000 + len(tasks)))
        return tasks[:total]

    def run_sims(self):
        from . import simulate as SIM

        self.state["phase"] = "simulation"
        self.save()
        os.environ["CHESSOPUS_FINAL_MODEL"] = self.best_path
        os.environ["CHESSOPUS_ACTIVE_MODEL"] = str(V3)
        games_path = SIMDIR / "games.jsonl"
        done = set()
        if games_path.exists():
            for line in games_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    done.add(json.loads(line)["task"])
        tasks = [t for t in self.sim_specs(self.sim_total) if t["task"] not in done]
        print(f"simulacion: {len(tasks)} pendientes de {self.sim_total}", flush=True)
        with open(games_path, "a", encoding="utf-8") as sink, \
                ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(SIM.run, t): t["task"] for t in tasks}
            finished = 0
            for fut in as_completed(futures):
                record = fut.result()
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                finished += 1
                self.state["sims_done"] = len(done) + finished
                if finished % 100 == 0:
                    self.save()
                    print(f"sims {self.state['sims_done']}/{self.sim_total} "
                          f"h={self.elapsed()/3600:.2f}", flush=True)
                if self.elapsed() > self.budget - 600:
                    print("presupuesto casi agotado: cierro simulacion", flush=True)
                    for other in futures:
                        other.cancel()
                    break
        self.state["sims_done"] = sum(
            1 for _ in open(games_path, encoding="utf-8") if _.strip())
        self.save()

    # ---------- cierre ----------
    def finalize(self):
        from . import simulate as SIM  # noqa: F401 (garantiza importable)

        report = dict(best_name=self.best_name, best_path=self.best_path,
                      best_val=self.best_metrics, elapsed_h=self.elapsed() / 3600)
        v3_metrics = eval_engine(self.val, self.v3)
        report["v3_val"] = v3_metrics
        if self.best_name != "v3":
            best_engine = PersonalEngine(self.best_path)
            report["best_foldc"] = eval_engine(self.foldc, best_engine)
            report["v3_foldc"] = eval_engine(self.foldc, self.v3)
            better_val = (self.best_metrics["all"]["mean_p"]
                          > v3_metrics["all"]["mean_p"] + 0.0005)
            ok_foldc = (report["best_foldc"]["all"]["mean_p"]
                        >= report["v3_foldc"]["all"]["mean_p"] - 0.001)
            report["promoted"] = bool(better_val and ok_foldc)
            if report["promoted"]:
                backup = OUT4 / "backups"
                backup.mkdir(parents=True, exist_ok=True)
                current = C.ACTIVE.read_bytes()
                atomic_write(backup / f"active-{digest(current)[:12]}.zip", current)
                atomic_write(C.ACTIVE, Path(self.best_path).read_bytes())
                atomic_write(OUT4 / "final.zip", Path(self.best_path).read_bytes())
                report["active_sha256"] = digest(C.ACTIVE.read_bytes())
        self.state["phase"] = "finalize"
        write_json(OUT4 / "stage2-report.json", report)
        self.save()
        return report

    def playwright(self):
        env = dict(os.environ)
        env["CHESSOPUS_MODEL_PATH"] = str(C.ACTIVE)
        env["CHESSOPUS_AUDIT_DIR"] = str(OUT4)
        log = OUT4 / "playwright.log"
        with open(log, "wb") as fh:
            subprocess.run([sys.executable, "-m", "history.playwright_check"],
                           cwd=str(ROOT.parents[1]), env=env, stdout=fh, stderr=fh,
                           timeout=600, check=False)

    def run(self, queue):
        self.state.setdefault("exp_start", len(self.state["done"]))
        self.save()
        print(f"inicio v4 best={self.best_name} val={self.best_metrics['all']}", flush=True)
        self.error_analysis(self.v3)
        self.run_experiments(queue)
        if self.elapsed() < self.budget - 1800:
            self.run_sims()
        report = self.finalize()
        self.playwright()
        self.state["phase"] = "done"
        self.save()
        print(json.dumps(report, default=str)[:1500], flush=True)


def experiment_queue():
    return [
        dict(name="habit_nll_only", kind="habit", moment_w=0.0, top1_w=0.0),
        dict(name="habit_moment100", kind="habit", moment_w=100.0),
        dict(name="habit_reg0001", kind="habit", reg=0.001),
        dict(name="habit_reg005", kind="habit", reg=0.05),
        dict(name="habit_dim16", kind="habit", extended=False),
        dict(name="habit_include_singleton", kind="habit", include_singleton=True),
        dict(name="blend_singleton_cal", kind="blend", param="singleton_beta"),
        dict(name="blend_book_cal", kind="blend", param="book_alpha"),
        dict(name="blend_phase_scales_cal", kind="blend", param="phase_scales"),
        dict(name="temp_085", kind="temp", factor=0.85),
        dict(name="temp_115", kind="temp", factor=1.15),
        dict(name="cat_depth6", kind="catboost", train_kw=dict(depth=6)),
        dict(name="cat_depth10", kind="catboost", train_kw=dict(depth=10)),
        dict(name="cat_lr008", kind="catboost", train_kw=dict(lr=0.08, iterations=700)),
        dict(name="cat_lr02", kind="catboost", train_kw=dict(lr=0.2, iterations=300)),
        dict(name="cat_l2_1", kind="catboost", train_kw=dict(l2=1.0)),
        dict(name="cat_l2_10", kind="catboost", train_kw=dict(l2=10.0)),
        dict(name="cat_rand2", kind="catboost", train_kw=dict(random_strength=2.0)),
        dict(name="cat_half30", kind="catboost", train_kw=dict(half_life=30)),
        dict(name="cat_half180", kind="catboost", train_kw=dict(half_life=180)),
        dict(name="cat_unweighted", kind="catboost", train_kw=dict(half_life=None)),
        dict(name="cat_seed7", kind="catboost", train_kw=dict(seed=7)),
        dict(name="cat_seed123", kind="catboost", train_kw=dict(seed=123)),
        dict(name="cat_shrink250", kind="catboost", train_kw=dict(shrink_to=250)),
        dict(name="ensemble3", kind="ensemble"),
        dict(name="habit_on_best_moment0", kind="habit", moment_w=0.0, top1_w=0.0),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-hours", type=float, default=7.0)
    parser.add_argument("--sim-total", type=int, default=10000)
    parser.add_argument("--max-experiments", type=int, default=0)
    args = parser.parse_args()
    orch = Orchestrator(args.budget_hours, args.sim_total, args.max_experiments)
    orch.run(experiment_queue())


if __name__ == "__main__":
    main()
