"""Orquestador local. El resultado de validación nunca escribe el modelo servido."""

import argparse
from contextlib import closing
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sqlite3
import time

from engine.personal import ACTIVE
from engine.probe import executable
from history.archive import digest, write_json
from history.stage3.simulation import positions
from . import ACTIVE_SHA, DATA, PUBLIC, STORE, TOTAL
from . import assessment, policy, simulate

DB = STORE / "simulations.sqlite3"
CANDIDATE = STORE / "candidate.json"
RETRO = PUBLIC / "retrospective.json"
INDEPENDENT = PUBLIC / "independent.json"
STATE = PUBLIC / "state.json"


def get(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def hash_file(path):
    import hashlib
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def active_unchanged():
    if hash_file(ACTIVE) != ACTIVE_SHA:
        raise ValueError("El SHA-256 productivo cambió")


def freeze(path, data):
    if path.exists():
        if get(path) != json.loads(json.dumps(data)):
            raise ValueError(f"El protocolo de {path.name} cambió")
    else:
        write_json(path, data)


def publish(**fields):
    import os
    state = get(STATE, {})
    state.setdefault("started_at", time.time())
    state.update(pid=os.getpid(), updated_at=time.time(), **fields)
    write_json(STATE, state)


def verify_candidate(checkpoint):
    body = {k: v for k, v in checkpoint.items() if k != "content_sha256"}
    if checkpoint["content_sha256"] != digest(json.dumps(body, sort_keys=True).encode()):
        raise ValueError("El checkpoint del candidato tiene una firma incorrecta")


def controls():
    base = STORE / "insumos/data/nk_martin/style-v6"
    return [base / f"fold-{index}/control.zip" for index in (1,2,3)]


def configure():
    active_unchanged()
    originals, ledger, windows = assessment.corpus()
    paths = dict(stable=str(ACTIVE), v1=str(DATA/"clone.zip"), v2=str(DATA/"style-v2/recent/candidate.zip"),
                 v3=str(DATA/"style-v3/final.zip"))
    starts = {str(k): v for k, v in positions().items()}
    if any(not starts.get(str(k)) for k in range(3)):
        raise ValueError("Faltan posiciones iniciales de alguna fase")
    corpus = dict(cutoff=max(row[2] for row in originals), known=sorted(
        {assessment.game_key(row[1]) for row in originals}), sha256=hash_file(DATA/"history.sqlite3"))
    freeze(STORE/"corpus.json", corpus)
    freeze(STORE/"starts.json", starts)
    package = Path(__file__).parent
    project = DATA.parents[1]
    signed_paths = [*sorted(package.glob("*.py")), *sorted((project/"engine").glob("*.py")),
                    project/"game/state.py", project/"history/stage3/simulation.py"]
    protocol = dict(name="stage5-residual-1", target=TOTAL, paths={k: hash_file(v) for k,v in paths.items()},
                    controls=[hash_file(p) for p in controls()], stockfish=hash_file(executable()),
                    code={p.relative_to(project).as_posix():hash_file(p) for p in signed_paths},
                    corpus_sha256=corpus["sha256"], cutoff=corpus["cutoff"], starts=hash_file(STORE/"starts.json"),
                    fit=dict(final_games=180, max_decisions_per_game=policy.FIT_PER_GAME,
                             features=list(policy.FEATURES), l2=policy.L2, loss_limit=policy.LOSS_LIMIT,
                             max_log_weight=policy.MAX_SHIFT, half_life_days=policy.HALF_LIFE_DAYS),
                    retrospective=dict(windows=windows, minimum_positive_windows=2),
                    independent=dict(games=assessment.MIN_HOLDOUT, selection="first_eligible_after_frozen_cutoff",
                        primary="per_game_mean_p", bootstrap=4000, min_delta_mean_p=.005,
                        ci95_lower_above_zero=True, max_delta_log_loss=0, min_delta_top1=-.01,
                        phase_floor=-.01, max_behavior_gap_increase=.05, min_stratum_n=200),
                    simulation=dict(direct=30_000, historical=10_000, stockfish=10_000,
                        elos=list(simulate.ELOS), nodes=simulate.NODES, max_plies=simulate.MAX_PLIES,
                        format="little-endian 16-bit UCI from/to/promotion, zlib", byteorder=__import__("sys").byteorder))
    freeze(PUBLIC/"protocol.json", protocol)
    return protocol, ledger, windows, starts, paths


def retrospective(ledger, windows, workers):
    all_records, results = [], []
    for fold, base in zip(windows, controls()):
        index = fold["index"]
        path = STORE/f"retrospective-{index}.json"
        saved = get(path)
        if saved is None:
            left,right = fold["calibration"]
            weights, fitted = assessment.train(str(base), assessment.games_in(ledger[left:right]), workers)
            left,right = fold["outer"]
            records = assessment.evaluate(str(base), weights, assessment.games_in(ledger[left:right]), workers)
            serial = [
                [{k:[a.tolist(), b.tolist(), n] for k,(a,b,n) in g.items()},
                 {k:v.tolist() for k,v in h.items()}] for g,h in records]
            saved = dict(weights=weights, fitted=fitted, records=serial)
            write_json(path,saved)
        records = saved["records"]
        all_records.extend(records)
        results.append(dict(window=index, scores=assessment.summarize(records), fitted=saved["fitted"]))
        publish(retrospective_completed=len(results))
    pooled = assessment.summarize(all_records)
    positive = sum(r["scores"]["all"]["metrics"]["mean_p"]["delta"] > 0 for r in results)
    write_json(RETRO, dict(windows=results, pooled=pooled, positive=positive,
                          passed=positive>=2 and assessment.gate(pooled)))


def format_metrics(report):
    a = report["all"]
    rows = [f"{a['games']} partidas y {a['decisions']} decisiones.",
            "", "| Métrica | Estable/control | Candidato | Δ e IC95 pareado |",
            "|---|---:|---:|---|"]
    for name, item in a["metrics"].items():
        low, high = item["ci95"]
        rows.append(f"| {name} | {item['base']:.4f} | {item['candidate']:.4f} | {item['delta']:+.4f} [{low:+.4f}, {high:+.4f}] |")
    return rows


def report(starts=None):
    closed = get(PUBLIC/"simulation-summary.json")
    if not closed:
        if starts is None:
            return
        groups, behavior = simulate.summarize(DB, starts)
        closed = dict(groups=groups, behavior=behavior, games=TOTAL)
        write_json(PUBLIC/"simulation-summary.json", closed)
    ret = get(RETRO)
    independent = get(INDEPENDENT, {})
    rows = ["# ChessOpus · Informe de etapa 5", "", f"**{closed['games']:,} simulaciones completadas.**",
            "", f"Modelo servido verificado mediante SHA-256 `{ACTIVE_SHA}`.",
            "", "## Simulaciones pareadas", "",
            "| Condición | Modelo | Partidas | Plies medios | Puntaje sobre partidas adjudicadas |",
            "|---|---|---:|---:|---:|"]
    from collections import defaultdict, Counter
    compact = defaultdict(Counter)
    for key, values in closed["groups"].items():
        opponent, elo, _, arm = key.split("/")
        compact[(opponent, elo, arm)].update(values)
    for (opponent, elo, arm), x in sorted(compact.items()):
        points = x["half_points"] / (2*x["scored"]) if x["scored"] else 0
        rows.append(f"| {opponent} {elo} | {arm} | {x['games']} | {x['plies']/x['games']:.1f} | {points:.2%} ({x['scored']}) |")
    rows.extend(["", "El detalle JSON desglosa fases, oportunidades de captura y jaque, y cambios de torre. Las partidas artificiales miden conducta y rendimiento competitivo.", ""])
    if ret:
        rows.extend(["## Reproducción retrospectiva", "", *format_metrics(ret["pooled"]),
                     "", f"Ventanas en dirección favorable: {ret['positive']}/3. Puerta retrospectiva: {'superada' if ret['passed'] else 'rechazada'}.",
                     "", "Estos cortes ya tuvieron uso experimental en etapas anteriores."])
    if independent.get("scores"):
        rows.extend(["", "## Confirmación en partidas nuevas", "", *format_metrics(independent["scores"]),
                     "", f"Puerta independiente: {'superada' if independent['passed'] else 'rechazada'}."])
    else:
        rows.extend(["", "## Confirmación en partidas nuevas", "",
                     f"Pendiente. La última revisión encontró {independent.get('available', 0)}/{assessment.MIN_HOLDOUT} partidas elegibles."])
    ready = bool(ret and ret["passed"] and independent.get("passed"))
    rows.extend(["", "## Estado de entrega", "",
                 "Candidato elegible para revisar la promoción; el modelo servido sigue vigente."
                 if ready else "El modelo estable sigue vigente. Las validaciones disponibles no habilitan la promoción.",
                 "", "La promoción requiere decisión humana y QA del candidato, incluida latencia bajo carga."])
    from history.archive import atomic_write
    atomic_write(PUBLIC/"informe-etapa5.md", ("\n".join(rows)+"\n").encode())


def holdout(workers):
    with simulate.lock(STORE/"holdout.lock"):
        active_unchanged()
        current = get(INDEPENDENT, {})
        if current.get("scores"):
            report()
            return
        freeze_path = STORE/"independent-cohort.json"
        frozen = get(freeze_path)
        if frozen is None:
            corpus = get(STORE/"corpus.json")
            available = assessment.fetch_holdout(corpus["cutoff"], set(corpus["known"]))
            if len(available) < assessment.MIN_HOLDOUT:
                write_json(INDEPENDENT, dict(available=len(available), target=assessment.MIN_HOLDOUT,
                           checked_at=time.time(), passed=False, ids=[r["id"] for r in available]))
                report()
                return
            frozen = available[:assessment.MIN_HOLDOUT]
            write_json(freeze_path, frozen)
        candidate = get(CANDIDATE)
        verify_candidate(candidate)
        evaluated = assessment.evaluate(str(ACTIVE), candidate["weights"],
                        [(g["end_time"],g["records"]) for g in frozen], workers)
        scores = assessment.summarize(evaluated)
        write_json(INDEPENDENT, dict(available=len(frozen), target=assessment.MIN_HOLDOUT,
                   checked_at=time.time(), candidate=candidate["content_sha256"],
                   cohort=hash_file(freeze_path), scores=scores, passed=assessment.gate(scores)))
        report()


def run(workers):
    with simulate.lock(STORE/"runner.lock"):
        protocol, ledger, windows, starts, paths = configure()
        publish(workers=workers, target=TOTAL, error=None)
        candidate = get(CANDIDATE)
        if candidate is None:
            publish(phase="fit", completed=0)
            weights, detail = assessment.train(str(ACTIVE), assessment.games_in(ledger[-180:]), workers)
            candidate = policy.checkpoint(ACTIVE, weights, detail)
            write_json(CANDIDATE, candidate)
        verify_candidate(candidate)
        active_unchanged()
        if not (PUBLIC/"simulation-summary.json").exists():
            publish(phase="simulations", candidate=candidate["content_sha256"])
            done = simulate.run(DB, dict(protocol, candidate=candidate["content_sha256"]), starts,
                        paths, candidate, workers, publish, lambda: (PUBLIC/"pause.request").exists())
            if done < TOTAL:
                publish(phase="paused", completed=done, pending=0, per_minute=0, eta_s=None)
                return
            report(starts)
        publish(phase="retrospective", completed=TOTAL, per_minute=0, pending=0, eta_s=None)
        if not RETRO.exists():
            retrospective(ledger, windows, workers)
        active_unchanged()
        report()
        publish(phase="done", completed=TOTAL, finished_at=time.time())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7, choices=range(1,13))
    parser.add_argument("--holdout-once", action="store_true")
    args = parser.parse_args()
    if not STORE.is_dir():
        raise SystemExit("No está disponible el disco I: de etapa 5")
    PUBLIC.mkdir(exist_ok=True)
    handler = RotatingFileHandler(STORE/"runner.log", maxBytes=512_000, backupCount=2, encoding="utf-8")
    logging.basicConfig(handlers=[handler], level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.holdout_once:
            holdout(args.workers)
        else:
            run(args.workers)
    except Exception as exc:
        logging.exception("Final de ejecución")
        if args.holdout_once:
            write_json(PUBLIC/"holdout-status.json", dict(last_error=str(exc), checked_at=time.time()))
        else:
            publish(phase="blocked" if isinstance(exc, ValueError) else "retry", error=str(exc))
        raise


if __name__ == "__main__":
    main()
