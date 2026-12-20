"""Contrastes externos, QA de finalistas y cierre autónomo desde checkpoints."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from engine.personal import PersonalEngine
from history.archive import write_json
from . import MODELS, OUT
from .data import arrays, ledger, read_games, repertoire, windows
from .evaluate import candidate_probabilities, labels, metric_rows
from .model import Candidate
from .report import render
from .run import engine_probs


def paired_subgroup(candidate, baseline, groups, mask, seed):
    idx = np.r_[0, np.cumsum([len(g["records"]) for g in groups])[:-1]]
    counts = np.add.reduceat(mask, idx)
    diffs = np.add.reduceat((candidate-baseline)*mask[:, None], idx, axis=0)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(groups), size=(4000, len(groups)))
    denom = counts[sampled].sum(axis=1)
    merged = diffs[sampled].sum(axis=1)[denom > 0] / denom[denom > 0, None]
    n = int(mask.sum())
    if not n:
        return dict(n=0)
    return dict(n=n, games=int((counts > 0).sum()), stats={
        key: dict(delta=float(diffs[:, j].sum()/n), ci95=np.quantile(merged[:, j], [.025, .975]).tolist())
        for key, j in (("mean_p", 0), ("top1", 1), ("top3", 2), ("top5", 3), ("log_loss", 4),
                       ("brier", 5), ("cpl", 9), ("loss_200cp", 13))})


def close_fold(fold, ledger_rows):
    root = OUT / f"fold-{fold['index']}"
    outcome, paired = root / "outer.json", root / "paired.npz"
    dest = root / "external-intervals.json"
    if dest.exists() or not outcome.exists() or not paired.exists():
        return
    result = json.loads(outcome.read_bytes())
    with np.load(paired) as bundle:
        candidate, control = bundle["candidate"], bundle["reference"]
    train = read_games(ledger_rows, fold["train"])
    outer = read_games(ledger_rows, fold["outer"])
    book = repertoire(train, 90)
    categories = [set(keys) for keys, _ in labels(outer, book)]
    elected = Path(result["path"])
    comparisons = {"chronological_control": control}
    # Solo los cortes posteriores a la calibración del artefacto histórico.
    if fold["index"] > 1:
        baseline = engine_probs(PersonalEngine(MODELS["stage2"]), outer)
        comparisons["historical_stage2_reused"] = metric_rows(baseline, arrays(outer, True))
    subsets = sorted(set.union(*categories))
    comparison_report = {name: {group: paired_subgroup(candidate, reference, outer,
        np.asarray([group in row for row in categories]), 3127)
        for group in subsets} for name, reference in comparisons.items()}
    write_json(dest, dict(name=result["selected"], path=str(elected), comparisons=comparison_report))


def quality():
    root = OUT / "fold-3"
    items = []
    for path in root.glob("*.json"):
        if path.name.endswith(".error.json"):
            continue
        data = json.loads(path.read_bytes())
        if "accepted" in data and data.get("path"):
            items.append(data)
    items.sort(key=lambda x: (x["metrics"]["all"]["top1"], x["metrics"]["all"]["mean_p"]), reverse=True)
    family = set()
    for item in items:
        loss = item["hypothesis"]["loss"]
        if loss in family:
            continue
        family.add(loss)
        out = OUT / "candidate-browser" / item["name"]
        report = out / "playwright-report.json"
        if report.exists() and "failure" not in json.loads(report.read_bytes()):
            continue
        out.mkdir(parents=True, exist_ok=True)
        with (out / "browser.log").open("wb") as log:
            code = subprocess.run([sys.executable, "-m", "history.stage3.browser", "--candidate",
                    "--model", item["path"]], stdout=log, stderr=subprocess.STDOUT, timeout=240,
                    check=False).returncode
        if code:
            print(f"QA falló para {item['name']}. Ver {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    timeline = ledger()
    folds = list(windows(timeline))
    deadline = time.time()+8*3600
    seen_evaluation = False
    while True:
        for fold in folds:
            close_fold(fold, timeline)
        if (OUT / "evaluation.json").exists() and not seen_evaluation:
            quality()
            seen_evaluation = True
        render()
        if not args.watch or time.time() > deadline:
            return
        phase = json.loads((OUT / "state.json").read_bytes()).get("phase")
        if phase in ("done", "budget_elapsed", "simulation_pending", "error", "interrupted"):
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
