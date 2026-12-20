"""Descarga serial de la PubAPI y caché verificable de los archivos originales."""

import gzip
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            tmp.write(data)
        except BaseException:
            tmp.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        for attempt in range(8):
            try:
                os.replace(temp_path, path)
                break
            except PermissionError as exc:
                if os.name != "nt" or exc.winerror not in (5, 32) or attempt == 7:
                    raise
                # Un lector de Windows puede retener brevemente el destino.
                time.sleep(0.02 * (attempt + 1))
    finally:
        temp_path.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(
        path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    )


def fetch(url, headers):
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                return response.read(), response.headers.get("ETag")
        except HTTPError as exc:
            if exc.code == 304:
                return None, None
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            delay = exc.headers.get("Retry-After", "")
            time.sleep(int(delay) if delay.isdecimal() else 2**attempt)
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def download(user, root, recheck=False, request=fetch, now=None):
    now = now or datetime.now(timezone.utc)
    base = f"https://api.chess.com/pub/player/{user}/games/"
    headers = {"User-Agent": f"ChessOpus/1.0 (Chess.com player: {user})"}
    index, _ = request(base + "archives", headers)
    urls = json.loads(index)["archives"]
    pattern = re.compile(re.escape(base) + r"\d{4}/(0[1-9]|1[0-2])")
    if not isinstance(urls, list) or any(not pattern.fullmatch(url) for url in urls):
        raise ValueError("Índice mensual inesperado")
    months = sorted({url[len(base) :] for url in urls})
    manifest_path = root / "archives.json"
    manifest = json.loads(manifest_path.read_bytes()) if manifest_path.exists() else {}
    if manifest.keys() - {month.replace("/", "-") for month in months}:
        raise ValueError(
            "El índice remoto dejó de incluir meses guardados. Revisar antes de continuar."
        )
    cutoff = now.year * 12 + now.month - 1
    for month in months:
        name = month.replace("/", "-")
        entry = manifest.get(name, {})
        year, number = map(int, month.split("/"))
        refresh = recheck or month == months[-1] or year * 12 + number >= cutoff
        # Revalidar también un mes que estaba abierto cuando se descargó por última vez.
        refresh |= entry.get("checked_month", "") <= name
        files = (
            ("json", root / "metadata" / (name + ".json.gz"), ""),
            ("pgn", root / "pgn" / (name + ".pgn"), "/pgn"),
        )
        updated = {}
        for kind, path, suffix in files:
            previous = entry.get(kind, {})
            valid = path.exists() and digest(path.read_bytes()) == previous.get(
                "sha256"
            )
            if valid and not refresh:
                updated[kind] = previous
                continue
            conditional = {}
            if valid and previous.get("etag"):
                conditional["If-None-Match"] = previous["etag"]
            data, etag = request(base + month + suffix, {**headers, **conditional})
            if data is None:
                if not conditional:
                    raise ValueError(f"304 sin copia válida: {path}")
                updated[kind] = previous
            else:
                payload = gzip.compress(data, mtime=0) if kind == "json" else data
                checksum = digest(payload)
                if not valid or checksum != previous.get("sha256"):
                    atomic_write(path, payload)
                updated[kind] = {"sha256": checksum, "etag": etag}
        updated["checked_month"] = (
            now.strftime("%Y-%m") if refresh else entry["checked_month"]
        )
        manifest[name] = updated
        write_json(manifest_path, manifest)
    return manifest
