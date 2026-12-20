"""Ciclo 2: CatBoost reentrenado con ponderacion temporal y capas reajustadas.

Entrena sobre las 1920 partidas de train (style-v2/recent) con peso por
antiguedad (semivida 90 dias, piso 0.015, igual que el repertorio), calibra
temperatura/muestreo/riesgo/habitos extendidos solo en calibration (65) y
evalua en validation (90). Guarda candidate.zip sin promoverlo.
"""

import io
import json
import sqlite3
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize

from engine.personal import PersonalEngine, sampling_features
from engine.probe import risk_features
from engine.style_features import FEATURES
from . import cycles as C
from .archive import atomic_write, digest, write_json
from .dataset import decisions, load_group, prepare
from .importer import ROOT


def game_weights(ids):
    with sqlite3.connect(ROOT / "history.sqlite3") as db:
        dates = dict(db.execute("SELECT id,end_time FROM games"))
        weights = []
        last = max(dates[i] for i in ids)
        for ident in ids:
            w = max(0.015, 2 ** ((dates[ident] - last) / (90 * 86400)))
            n = db.execute(
                "SELECT count(*) FROM moves WHERE game_id=? AND own=1", (ident,)
            ).fetchone()[0]
            weights += [w] * n
    return np.array(weights)


def train_catboost(X, y, row_weight):
    model = CatBoostClassifier(
        iterations=450,
        depth=8,
        learning_rate=0.13,
        random_seed=42,
        thread_count=12,
        verbose=100,
        allow_writing_files=False,
    )
    model.fit(X, y, sample_weight=row_weight)
    return model


def calibrate_temperature(model, games):
    items = []
    for game in games:
        for rec in game:
            if sum(C.book_counts(rec).values()) >= 1:
                continue
            raw = C.catboost_raw(model, rec["rows"])
            items.append((raw, rec["chosen"]))
    best = None
    for temp in (0.55, 0.7, 0.85, 1.0, 1.15, 1.3):
        nll = float(np.mean([
            -np.log(max(C.softmax(raw / temp)[a], 1e-12)) for raw, a in items
        ]))
        if best is None or nll < best[1]:
            best = (temp, nll)
    return best


def fit_sampling(model, games, temperature):
    groups, targets, quality, habits = [], [], [], []
    for game in games:
        for rec in game:
            if sum(C.book_counts(rec).values()) >= 1 or len(rec["rows"]) < 2:
                continue
            raw = C.catboost_raw(model, rec["rows"])
            feats = sampling_features(raw, rec["rows"], temperature, rec["tactical"])
            loss = rec["loss"]
            groups.append(feats)
            targets.append(rec["chosen"])
            quality.append(np.column_stack((
                loss >= 50, loss >= 100, loss >= 200, np.minimum(loss, 500) / 500
            )))
            habits.append(feats[:, 1:-1])
    x = np.concatenate(groups)
    q = np.concatenate(quality)
    h = np.concatenate(habits)
    lengths = np.array([len(g) for g in groups])
    offsets = np.r_[0, lengths.cumsum()[:-1]]
    labels = offsets + np.array(targets)
    start = np.zeros(x.shape[1]); start[0] = 1.0

    def measurements(w):
        scores = x @ w
        e = np.exp(scores - np.repeat(np.maximum.reduceat(scores, offsets), lengths))
        p = e / np.repeat(np.add.reduceat(e, offsets), lengths)
        return (
            -np.log(np.maximum(p[labels], 1e-50)).mean(),
            (p @ h) / len(groups) - h[labels].mean(axis=0),
            (p @ q) / len(groups) - q[labels].mean(axis=0),
        )

    def objective(w):
        nll, style, errors = measurements(w)
        return nll + 32 * float(errors @ errors) + 10 * float(style @ style) + 0.01 * float(((w - start) ** 2).sum())

    opt = minimize(objective, start, method="L-BFGS-B",
                   bounds=[(0.6, 4)] + [(-2, 2)] * (x.shape[1] - 2) + [(0.0, 2.0)])
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.tolist(), len(groups)


def fit_risk(model, games, temperature, sampling_weights):
    policy = dict(temperature=temperature, sampling_weights=sampling_weights)
    Xs, chosen, sizes = [], [], []
    for game in games:
        for rec in game:
            if sum(C.book_counts(rec).values()) >= 1 or len(rec["rows"]) < 2:
                continue
            raw = C.catboost_raw(model, rec["rows"])
            base = C.base_scores(rec, raw, policy)
            feats = np.column_stack((base - base.max(), risk_features(rec["loss"], rec["rows"])))
            Xs.append(feats); chosen.append(rec["chosen"]); sizes.append(len(feats))
    X = np.concatenate(Xs).astype(float)
    sizes = np.array(sizes)
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    labels = offsets + np.array(chosen)
    start = np.zeros(X.shape[1]); start[0] = 1.0

    def objective(w):
        scores = X @ w
        scores = scores - np.repeat(np.maximum.reduceat(scores, offsets), sizes)
        e = np.exp(scores)
        p = e / np.repeat(np.add.reduceat(e, offsets), sizes)
        return -np.log(np.maximum(p[labels], 1e-50)).mean() + 0.002 * float(((w - start) ** 2).sum())

    opt = minimize(objective, start, method="L-BFGS-B",
                   bounds=[(0.55, 1.6)] + [(-2.0, 2.0)] * (X.shape[1] - 1))
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.tolist(), len(sizes)


def build_candidate(model, policy):
    with tempfile.TemporaryDirectory() as tmp:
        cbm = Path(tmp) / "model.cbm"
        model.save_model(str(cbm))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("model.cbm", cbm.read_bytes())
            z.writestr("policy.json", json.dumps(policy, separators=(",", ":")))
    return buf.getvalue()


def main():
    cal = C.load("calibration", C.RECENT_SPLITS["calibration"])
    val = C.load("validation", C.RECENT_SPLITS["validation"])
    active = PersonalEngine(C.ACTIVE)
    out = {}
    # 1) Rasgos de train (solo candidates, sin Stockfish)
    with tempfile.TemporaryDirectory(prefix="chessopus-c2-") as tmp:
        stage = Path(tmp)
        groups = prepare(ROOT, {"train": C.RECENT_SPLITS["train"]}, stage)
        X, chosen, sizes = load_group(groups["train"])
    print(f"train rows={len(X)} decisions={len(sizes)}", flush=True)
    gw = game_weights(C.RECENT_SPLITS["train"])
    assert len(gw) == len(sizes), (len(gw), len(sizes))
    y = np.zeros(len(X), dtype=np.uint8)
    y[np.cumsum(sizes) - sizes + chosen] = 1
    row_weight = np.repeat(gw, sizes)
    # 2) CatBoost ponderado
    model = train_catboost(X, y, row_weight)
    del X, y
    temp, temp_nll = calibrate_temperature(model, cal)
    print(f"temperatura={temp} nll={temp_nll}", flush=True)
    sampling_w, n_sampling = fit_sampling(model, cal, temp)
    risk_w, n_risk = fit_risk(model, cal, temp, sampling_w)
    policy = {
        "schema": 1,
        "features": FEATURES,
        "user": "nk_martin",
        "temperature": temp,
        "positions": C.PREFS["positions"],
        "recent_book": C.PREFS["recent_book"],
        "habits": C.PREFS["habits"],
        "sampling_weights": sampling_w,
        "risk_weights": risk_w,
        "probe": {"engine": "Stockfish 19", "depth": 5},
    }
    engine2 = SimpleNamespace(model=model, policy=policy)
    habit_w, habit_fun, habit_n = C.fit_habits(cal, engine2, C.PREFS["habits"], extended=True)
    policy["habit_weights"] = habit_w
    out.update(dict(temperature=temp, sampling_n=n_sampling, risk_n=n_risk,
                    habit_n=habit_n, habit_fun=habit_fun,
                    sampling_weights=sampling_w, risk_weights=risk_w,
                    habit_weights=habit_w,
                    feature_importance=dict(zip(FEATURES, model.feature_importances_.tolist()))))
    # 3) Evaluacion en validation (90) contra activo y E2 del ciclo 1
    p_new = C.stack_probs(val, engine2, C.PREFS["habits"], habit_w, extended=True)
    out["cycle2_val"] = C.evaluate(val, p_new)
    cycle1 = json.loads((C.OUT / "cycle1.json").read_bytes())
    out["cycle1_E2_val"] = cycle1["E2_extended_val"]
    out["active_val"] = cycle1["E0_active_val"]
    payload = build_candidate(model, policy)
    atomic_write(C.OUT / "cycle2-candidate.zip", payload)
    out["candidate_sha256"] = digest(payload)
    out["candidate_size"] = len(payload)
    write_json(C.OUT / "cycle2.json", out)
    print("cycle2 all", out["cycle2_val"]["all"], flush=True)
    print("cycle2 unseen", out["cycle2_val"].get("unseen"), flush=True)
    C.checkpoint("cycle2-done", dict(
        sha256=out["candidate_sha256"], all=out["cycle2_val"]["all"],
        unseen=out["cycle2_val"].get("unseen")))


if __name__ == "__main__":
    main()
