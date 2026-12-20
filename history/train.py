"""Entrena desde cero, calibra el muestreo y audita la política con partidas reservadas."""

import sqlite3
import tempfile
from pathlib import Path
import chess.engine

from .dataset import prepare, split_games
from .importer import ROOT


def main():
    from engine.probe import executable
    from .archive import atomic_write
    from .calibration import calibrate_model
    from .quality import evaluate_quality
    from .risk import main as fit_risk
    from .validate import main as validate
    from .summary import clone_report

    binary = executable()
    with tempfile.TemporaryDirectory(prefix="chessopus-train-") as tmp:
        stage = Path(tmp)
        with (
            sqlite3.connect(ROOT / "history.sqlite3") as live,
            sqlite3.connect(stage / "history.sqlite3") as db,
        ):
            live.backup(db)
            splits = split_games(db)
            print({k: len(v) for k, v in splits.items()}, flush=True)
            groups = prepare(stage, splits, stage)
            from .fit import fit

            fit(db, stage, splits, groups)
        with chess.engine.SimpleEngine.popen_uci(binary) as referee:
            referee.configure({"Threads": 1, "Hash": 32})
            calibrate_model(referee, stage)
        fit_risk(stage)
        validate(stage)
        evaluate_quality(stage, binary)
        clone_report(stage)
        for name in (
            "splits.json",
            "calibration.json",
            "risk.json",
            "validation.json",
            "quality.json",
            "informe.md",
            "clone.zip",
        ):
            atomic_write(ROOT / name, (stage / name).read_bytes())


if __name__ == "__main__":
    main()
