"""Supervisor de simulaciones congeladas con reanudación desde SQLite.

Un worker que muere deja el ``ProcessPoolExecutor`` en estado roto
(``BrokenProcessPool``). Esta envoltura reintenta la misma corrida firmada hasta
alcanzar el objetivo, sin tocar ``simulation.py`` (cuyo SHA-256 forma parte del
protocolo) ni repetir tareas ya persistidas.

Uso desde la raíz:

    .venv/Scripts/python.exe -u -m history.stage3.supervise \
        --name stage2-control --games 4000 --workers 9 --hours 7
"""

import argparse
import os
import sqlite3
import time
import traceback
from pathlib import Path

from history.archive import write_json
from . import MODELS, simulation


def completed(name):
    with sqlite3.connect(simulation.FILE) as db:
        simulation.schema(db)
        return db.execute("SELECT count(*) FROM games WHERE run=?", (name,)).fetchone()[0]


def status(value):
    write_json(simulation.OUT / "simulation-state.json",
               {**value, "pid": os.getpid(), "updated_at": time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="stage2-control")
    parser.add_argument("--model", default=str(MODELS["stage2"]))
    parser.add_argument("--games", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--hours", type=float, default=7)
    parser.add_argument("--attempts", type=int, default=40)
    args = parser.parse_args()
    model = Path(args.model)
    for attempt in range(1, args.attempts + 1):
        done = completed(args.name)
        if done >= args.games:
            print(f"{args.name}: {done}/{args.games} completo", flush=True)
            break
        print(f"{args.name}: intento {attempt}, {done}/{args.games}", flush=True)
        try:
            simulation.run(args.name, model, args.games, args.workers,
                           time.time() + args.hours * 3600, status)
        except Exception:
            traceback.print_exc()
            time.sleep(10)
    try:
        simulation.summary()
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    main()
