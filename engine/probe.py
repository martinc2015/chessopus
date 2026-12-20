"""Medición local de alternativas. La elección y la tolerancia provienen del modelo personal."""

import atexit
from concurrent.futures import Future
import io
import os
import platform
import shutil
import threading
import zipfile
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

import chess.engine
import numpy as np

from history.archive import atomic_write, digest

RELEASE = "https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-windows-x86-64-universal.zip"
ZIP_HASH = "3c8bf1f9ea66a09350a40df4f632288285ac206d99f33ab5842c408fc30b48a7"
EXE_HASH = "45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0"
DEPTH = 5


@lru_cache(maxsize=1)
def executable():
    custom = os.environ.get("CHESSOPUS_STOCKFISH") or shutil.which("stockfish")
    if custom:
        return custom
    if os.name != "nt" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError(
            "Instalá Stockfish 19 y configurá CHESSOPUS_STOCKFISH con la ruta al ejecutable."
        )
    path = (
        Path(os.environ["LOCALAPPDATA"])
        / "ChessOpus"
        / "stockfish-19"
        / "stockfish.exe"
    )
    if path.exists() and digest(path.read_bytes()) == EXE_HASH:
        return str(path)
    with urlopen(
        Request(RELEASE, headers={"User-Agent": "ChessOpus/1"}), timeout=120
    ) as response:
        payload = response.read()
    if digest(payload) != ZIP_HASH:
        raise ValueError(
            "La descarga de Stockfish difiere de la publicación verificada"
        )
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        (filename,) = [p for p in z.namelist() if p.endswith(".exe")]
        binary = z.read(filename)
    if digest(binary) != EXE_HASH:
        raise ValueError("El ejecutable difiere de la versión esperada")
    atomic_write(path, binary)
    return str(path)


@lru_cache(maxsize=1)
def local_probe():
    # python-chess hereda el estado daemon al crear su hilo de E/S.
    # Así atexit puede enviar quit antes de que el intérprete espere ese hilo.
    started = Future()

    def launch():
        try:
            started.set_result(
                chess.engine.SimpleEngine.popen_uci(executable(), timeout=30)
            )
        except BaseException as exc:
            started.set_exception(exc)

    threading.Thread(target=launch, daemon=True).start()
    engine = started.result()
    if engine.id["name"] != "Stockfish 19":
        engine.quit()
        raise ValueError("El perfil personal fue calibrado con Stockfish 19")
    engine.configure({"Threads": 1, "Hash": 16})
    atexit.register(engine.quit)
    return engine


def losses(board, moves):
    if len(moves) == 1:
        return np.zeros(1)
    info = local_probe().analyse(
        board.copy(stack=False),
        chess.engine.Limit(depth=DEPTH),
        multipv=len(moves),
        game=object(),
    )
    scores = {
        i["pv"][0]: np.clip(
            i["score"].pov(board.turn).score(mate_score=1000), -1000, 1000
        )
        for i in info
    }
    best = max(scores.values())
    return np.asarray([best - scores[m] for m in moves])


def risk_features(loss, rows):
    from .style_features import FEATURES

    col = lambda name: rows[:, FEATURES.index(name)]
    risk = np.log1p(loss / 50.0)
    return np.column_stack(
        (
            risk,
            loss >= 25,
            loss >= 50,
            loss >= 100,
            loss >= 200,
            risk * (col("phase") == 0),
            risk * (col("phase") == 2),
            risk * (col("balance") >= 3),
            risk * (col("balance") <= -3),
            risk * (col("victim") > 0),
            risk * col("check"),
            risk * col("material_offer"),
            risk * (col("piece") == 1),
            risk * (col("piece") == 5),
            risk * (np.mean(loss <= 50) < 0.15),
            risk * (col("white") == 1),
        )
    )
