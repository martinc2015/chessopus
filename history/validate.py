"""Mide la versión exacta del modelo guardado frente a las partidas reservadas."""

import json
import sqlite3
import tempfile
from pathlib import Path
import numpy as np

from engine.personal import PersonalEngine, sampling_features
from engine.probe import risk_features
from .archive import digest, write_json
from .dataset import prepare, load_group
from .fit import alternatives, audit
from .importer import ROOT


def main(root=ROOT):
    splits = json.loads((root / "splits.json").read_text())
    clone = PersonalEngine(root / "clone.zip")
    report = json.loads((root / "validation.json").read_text())
    with (
        tempfile.TemporaryDirectory() as tmp,
        sqlite3.connect(root / "history.sqlite3") as db,
    ):
        probe = "risk_weights" in clone.policy
        paths = prepare(
            root,
            {"validation": splits["validation"]},
            Path(tmp),
            tactical="sampling_weights" in clone.policy,
            probe=probe,
        )
        X, chosen, sizes = load_group(paths["validation"])
        groups = alternatives(db, splits["validation"], clone.policy["positions"])
        raw = clone.model.predict(X, prediction_type="RawFormulaVal", thread_count=6)
        temperature = clone.policy["temperature"]
        losses = None
        if "sampling_weights" in clone.policy:
            parts, loss_parts = [], []
            for path in paths["validation"]:
                with np.load(path) as data:
                    parts.append(data["tactical"])
                    if probe:
                        loss_parts.append(data["losses"])
            raw = (
                sampling_features(raw, X, temperature, np.concatenate(parts))
                @ clone.policy["sampling_weights"]
            )
            temperature = 1.0
            if probe:
                losses = np.concatenate(loss_parts)
                end = 0
                for size in sizes:
                    start, end = end, end + size
                    segment = slice(start, end)
                    features = np.column_stack(
                        (
                            raw[segment] - raw[segment].max(),
                            risk_features(losses[segment], X[segment]),
                        )
                    )
                    raw[segment] = features @ clone.policy["risk_weights"]
        report.update(audit(raw, X, groups, sizes, chosen, temperature, losses))
        report["model_sha256"] = digest((root / "clone.zip").read_bytes())
        write_json(root / "validation.json", report)
        print(report["groups"]["all"])


if __name__ == "__main__":
    main()
