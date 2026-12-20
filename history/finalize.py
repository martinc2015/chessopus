"""Promocion del modelo elegido y verificacion independiente con el motor real.

Compara activo v2, ciclo 2 y ciclo 3 en validation (90) y en el fold-C
intocado (40), elige segun mean_p sin regresion por fase, guarda respaldo
del modelo anterior, promueve a style-v2/active.zip y reevalua con
PersonalEngine.probabilities (la via real de juego) sobre ambos conjuntos.
"""

import json
import shutil
import sqlite3
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import chess
import numpy as np

from engine.personal import PersonalEngine
from . import cycles as C
from .archive import atomic_write, digest, write_json
from .dataset import decisions
from .importer import ROOT

BACKUP = C.OUT / "backups"


def better(new, base):
    if new["all"]["mean_p"] <= base["all"]["mean_p"]:
        return False
    for ph in ("opening", "middle", "ending"):
        old = base.get(f"unseen_{ph}")
        newv = new.get(f"unseen_{ph}")
        if old and newv and newv["mean_p"] < old["mean_p"] - 0.01:
            return False
    return True


@lru_cache(maxsize=1)
def _engine(path):
    return PersonalEngine(path)


def verify_game(task):
    path, ident = task
    engine = _engine(path)
    records = []
    with sqlite3.connect(ROOT / "history.sqlite3") as db:
        rows = list(decisions(db, ident))
    for fen, actual, prev in rows:
        board = chess.Board(fen)
        moves, p, book = engine.probabilities(
            board, previous=chess.Move.from_uci(prev) if prev else None
        )
        uci = [m.uci() for m in moves]
        from engine.style_features import phase

        records.append(dict(
            chosen=uci.index(actual), p=p, book=book,
            phase=phase(board), white=int(board.turn),
        ))
    return records


def verify(path, ids):
    with ProcessPoolExecutor(max_workers=12) as pool:
        games = list(pool.map(verify_game, [(path, i) for i in ids]))
    buckets = {}
    for label, filt in (
        ("all", lambda r: True),
        ("book", lambda r: r["book"]),
        ("unseen", lambda r: not r["book"]),
        ("opening", lambda r: r["phase"] == 0),
        ("middle", lambda r: r["phase"] == 1),
        ("ending", lambda r: r["phase"] == 2),
    ):
        obs = [r for g in games for r in g if filt(r)]
        if obs:
            buckets[label] = dict(
                n=len(obs),
                mean_p=float(np.mean([r["p"][r["chosen"]] for r in obs])),
                top1=float(np.mean([r["p"].argmax() == r["chosen"] for r in obs])),
            )
    return buckets


def main(force_candidate=None):
    OUT = C.OUT
    cycle1 = json.loads((OUT / "cycle1.json").read_bytes())
    cycle2 = json.loads((OUT / "cycle2.json").read_bytes())
    candidates = [
        ("cycle2", OUT / "cycle2-candidate.zip", cycle2["cycle2_val"]),
    ]
    c3_path = OUT / "cycle3.json"
    if c3_path.exists():
        c3 = json.loads(c3_path.read_bytes())
        candidates.append(("cycle3", OUT / "cycle3-candidate.zip", c3["cycle3_val"]))
    base = cycle1["E2_extended_val"]
    chosen_name, chosen_path, chosen_metrics = "cycle1_E2", None, base
    for name, path, metrics in candidates:
        if better(metrics, chosen_metrics):
            chosen_name, chosen_path, chosen_metrics = name, path, metrics
    if force_candidate:
        chosen_name = force_candidate
        chosen_path = OUT / f"{force_candidate}-candidate.zip"
    report = dict(chosen=chosen_name, chosen_metrics=chosen_metrics,
                  base_cycle1_E2=base, active_v2=cycle1["E0_active_val"],
                  cycle2=cycle2["cycle2_val"])
    if c3_path.exists():
        report["cycle3"] = json.loads(c3_path.read_bytes())["cycle3_val"]
    if chosen_path is None:
        # El ganador es la capa E2: se construye sobre el activo v2.
        engine = PersonalEngine(str(C.ACTIVE))
        payload_path = OUT / "cycle1-final.zip"
        buf = __import__("io").BytesIO()
        with zipfile.ZipFile(C.ACTIVE) as old, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("model.cbm", old.read("model.cbm"))
            policy = engine.policy
            policy["habit_weights"] = cycle1["E2_fit"]["w"]
            z.writestr("policy.json", json.dumps(policy, separators=(",", ":")))
        atomic_write(payload_path, buf.getvalue())
        chosen_path = payload_path
    payload = chosen_path.read_bytes()
    BACKUP.mkdir(parents=True, exist_ok=True)
    old_active = C.ACTIVE.read_bytes()
    atomic_write(BACKUP / f"active-{digest(old_active)[:12]}.zip", old_active)
    atomic_write(OUT / "final.zip", payload)
    atomic_write(C.ACTIVE, payload)
    report["final_sha256"] = digest(payload)
    report["backup_sha256"] = digest(old_active)
    # Verificacion con la via real (PersonalEngine) en validation y fold-C
    report["verify_validation"] = verify(str(OUT / "final.zip"), C.RECENT_SPLITS["validation"])
    report["verify_foldc"] = verify(str(OUT / "final.zip"), C.fold_c())
    report["verify_active_on_foldc"] = verify(str(BACKUP / f"active-{digest(old_active)[:12]}.zip"), C.fold_c())
    write_json(OUT / "final-report.json", report)
    print(json.dumps(report, indent=1)[:3000], flush=True)
    C.checkpoint("final-done", dict(chosen=chosen_name, sha256=report["final_sha256"]))


if __name__ == "__main__":
    main()
