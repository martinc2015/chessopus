"""Contrasta fuentes originales, SQLite, archivos de modelo y simulaciones."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import io
import json
import pickle
import sqlite3
from urllib.request import Request, urlopen

import chess
import chess.pgn
import numpy as np

from engine.personal import ACTIVE, PersonalEngine
from engine.style_features import candidates, material, phase
from game.state import game_outcome
from history.archive import digest, write_json
from history.cycles import RECENT_SPLITS, fold_c
from history.dataset import decisions
from history.importer import USER
from . import MODELS, OUT, ROOT, V3, V4


def database():
    return sqlite3.connect((ROOT / "history.sqlite3").as_uri() + "?mode=ro", uri=True)


def games_from_pgn(stream):
    while (game := chess.pgn.read_game(stream)) is not None:
        yield game


def local_sources():
    manifest = json.loads((ROOT / "archives.json").read_bytes())
    flags = defaultdict(list)
    seen, urls, splits = set(), set(), Counter()
    counts = Counter()
    with database() as db:
        baseline = {r[0]: r[1:] for r in db.execute(
            "SELECT id,url,end_time,color,opponent,rating,opponent_rating,rated,mode,control,"
            "result,termination,eco,opening,initial_fen FROM games")}
        links = set(db.execute("SELECT month,game_id FROM sources"))
        counts["sql_games"] = len(baseline)
        counts["sql_moves"] = db.execute("SELECT count(*) FROM moves").fetchone()[0]
        integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
        foreign_keys = list(db.execute("PRAGMA foreign_key_check"))
        for month, item in sorted(manifest.items()):
            meta = (ROOT / "metadata" / f"{month}.json.gz").read_bytes()
            pgn = (ROOT / "pgn" / f"{month}.pgn").read_bytes()
            for field, blob in (("json", meta), ("pgn", pgn)):
                counts["files"] += 1
                if digest(blob) != item[field]["sha256"]:
                    flags["hash"].append([month, field])
            batch = {}
            for game in json.loads(gzip.decompress(meta))["games"]:
                counts["records"] += 1
                splits[game["rules"]] += 1
                ident, url = game.get("uuid") or game["url"], game["url"]
                header = chess.pgn.read_headers(io.StringIO(game["pgn"]))
                if ident in seen or url in urls:
                    flags["duplicate"].append(ident)
                seen.add(ident)
                urls.add(url)
                batch[header["Link"]] = game
            for game in games_from_pgn(io.StringIO(pgn.decode("utf-8-sig"))):
                source = batch.pop(game.headers.get("Link"), None)
                if source is None:
                    flags["pgn_without_metadata"].append(dict(game.headers))
                    continue
                ident = source.get("uuid") or source["url"]
                original = chess.pgn.read_game(io.StringIO(source["pgn"]))
                uci = [m.uci() for m in game.mainline_moves()]
                if (dict(game.headers) != dict(original.headers) or
                    uci != [m.uci() for m in original.mainline_moves()] or
                    game.errors or original.errors):
                    flags["different_pgn"].append(ident)
                if source["rules"] != "chess":
                    continue
                colors = [c for c in ("white", "black") if source[c]["username"].casefold() == USER]
                if len(colors) != 1:
                    flags["account"].append(ident)
                    continue
                color = colors[0]
                mine = source[color]
                other = source["black" if color == "white" else "white"]
                if game.headers[color.title()].casefold() != USER:
                    counts["historical_username"] += 1
                board = game.board()
                result = game.headers["Result"]
                status = {"*": "unfinished", "1/2-1/2": "draw"}.get(result)
                if status is None:
                    status = "win" if (result == "1-0") == (color == "white") else "loss"
                utc_end = datetime.fromtimestamp(source["end_time"], timezone.utc)
                counts["end_month_differs_from_archive"] += int(utc_end.strftime("%Y-%m") != month)
                counts["unfinished"] += int(status == "unfinished")
                counts[color] += 1
                opening = game.headers.get("ECOUrl", source.get("eco", "")).split("/openings/")[-1]
                expected = (source["url"], source["end_time"], color, other["username"],
                    mine.get("rating"), other.get("rating"), int(source["rated"]), source["time_class"],
                    source["time_control"], status, mine["result"], game.headers.get("ECO", "?"),
                    opening or "Sin clasificar", board.fen())
                if expected != baseline.pop(ident, None):
                    flags["sql_game"].append(ident)
                if (month, ident) not in links:
                    flags["sql_source"].append([month, ident])
                links.discard((month, ident))
                replay, own = [], 0
                for ply, move in enumerate(game.mainline_moves(), 1):
                    is_own = int(board.turn == (color == "white"))
                    replay.append((ply, is_own, board.fen(), move.uci(), board.san(move)))
                    own += is_own
                    board.push(move)
                if board.epd() != chess.Board(source["fen"]).epd():
                    flags["final_fen"].append(ident)
                sql = list(db.execute(
                    "SELECT ply,own,fen,uci,san FROM moves WHERE game_id=? ORDER BY ply", (ident,)))
                if sql != replay:
                    flags["sql_moves"].append(ident)
                counts["own_moves"] += own
                counts["opponent_moves"] += len(replay) - own
                counts["no_own"] += int(not own)
            if batch:
                flags["missing_pgn"].extend(batch)
    flags["unexpected_sql_game"].extend(baseline)
    flags["unexpected_sql_source"].extend(sorted(links))
    flags["foreign_keys"].extend(foreign_keys)
    return dict(counts=counts, rules=splits, integrity=integrity,
                flags={k: v for k, v in flags.items() if v}, months=list(manifest))


def remote_month(url):
    name = "-".join(url.split("/")[-2:])
    with urlopen(Request(url, headers={"User-Agent": f"ChessOpus accuracy audit ({USER})"}), timeout=20) as response:
        remote = json.load(response)["games"]
    local = ROOT / "metadata" / f"{name}.json.gz"
    local_games = json.loads(gzip.decompress(local.read_bytes()))["games"] if local.exists() else []
    local_ids = {g["url"]: g for g in local_games}
    remote_ids = {g["url"]: g for g in remote}
    return name, dict(local=len(local_games), remote=len(remote), added=sorted(remote_ids.keys()-local_ids),
        missing=sorted(local_ids.keys()-remote_ids), changed=[
            url for url in sorted(local_ids.keys() & remote_ids.keys())
            if any(local_ids[url].get(k) != remote_ids[url].get(k)
                   for k in ("uuid", "end_time", "rules", "fen", "pgn"))])


def remote_sources():
    base = f"https://api.chess.com/pub/player/{USER}/games/archives"
    with urlopen(Request(base, headers={"User-Agent": f"ChessOpus accuracy audit ({USER})"}), timeout=20) as response:
        archives = json.load(response)["archives"]
    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        pending = {executor.submit(remote_month, url): url for url in archives}
        for future, url in pending.items():
            try:
                month, evidence = future.result()
                results[month] = evidence
            except (OSError, ValueError) as exc:
                errors[url] = str(exc)
    return dict(archives=len(archives), months=results, errors=errors, checked_at=datetime.now(timezone.utc).isoformat())


def context(board):
    def types(color):
        return "".join(chess.piece_symbol(p) * len(board.pieces(p, color)) for p in range(2, 6))
    us, them = types(board.turn), types(not board.turn)
    families = "".join(sorted(set(us + them)))
    advantage = material(board, board.turn) - material(board, not board.turn)
    balance = "behind" if advantage < -1 else "ahead" if advantage > 1 else "equal"
    return families or "pawns", balance, board.occupied.bit_count() // 4


def historical_sim(item):
    board, flags, endings = chess.Board(), Counter(), Counter()
    player = item.get("clone_color")
    for ply, move in enumerate(item["moves"].split()):
        mv = chess.Move.from_uci(move)
        if not board.is_legal(mv):
            flags["illegal"] += 1
            break
        if phase(board) == 2 and (player is None or board.turn == (player == "white")):
            legal = list(board.legal_moves)
            cap = board.is_capture(mv)
            check = board.gives_check(mv)
            key = context(board)
            endings[key + ("n",)] += 1
            endings[key + ("capture",)] += cap
            endings[key + ("check",)] += check
            endings[key + ("capture_available",)] += cap or any(map(board.is_capture, legal))
            endings[key + ("check_available",)] += check or any(map(board.gives_check, legal))
        board.push(mv)
    outcome = game_outcome(board)
    flags["length_mismatch"] += len(board.move_stack) != item["ply"]
    flags["result_mismatch"] += (outcome.result() if outcome else "*") != item["result"]
    flags["termination_mismatch"] += (outcome.termination.name if outcome else "max_ply") != item["termination"]
    return flags, endings


def audit_simulations():
    records = [json.loads(line) for line in (V4 / "sim/games.jsonl").read_text(encoding="utf-8").splitlines()]
    n_ids = len({r["task"] for r in records})
    tallies = Counter((r["kind"], r["label"]) for r in records)
    paths = Counter((r.get("white"), r.get("black")) for r in records if "white" in r)
    flags, endings = Counter(), Counter()
    with ProcessPoolExecutor(max_workers=8) as pool:
        for record, (errors, observations) in zip(records, pool.map(historical_sim, records, chunksize=12)):
            flags.update(errors)
            if record["kind"] == "selfplay":
                endings.update(observations)
    return dict(games=len(records), unique_tasks=n_ids, errors=flags, groups=[[*k, n] for k, n in tallies.items()],
        model_paths=[[*p, n] for p, n in paths.items()], terminations=Counter(r["termination"] for r in records),
        selfplay_endings=[[*k, n] for k, n in sorted(endings.items())],
        per_record_hashes=any("model_sha256" in r for r in records))


def history_metrics(probabilities, chosen):
    selected = np.array([p[j] for p, j in zip(probabilities, chosen)])
    optimistic_rank = [1 + (p > p[j]).sum() for p, j in zip(probabilities, chosen)]
    exact_rank = [1 + int(np.flatnonzero(np.argsort(-p, kind="stable") == j)[0])
                  for p, j in zip(probabilities, chosen)]
    return dict(n=len(chosen), mean_p=selected.mean().item(),
        top1=float(np.mean(np.asarray(exact_rank) == 1)), top1_optimistic=float(np.mean(np.asarray(optimistic_rank) == 1)),
        top3=float(np.mean(np.asarray(exact_rank) <= 3)), top5=float(np.mean(np.asarray(exact_rank) <= 5)),
        zero_probability=int((selected == 0).sum()), log_loss=float(-np.log(np.maximum(selected, 1e-12)).mean()))


def replay_model(task):
    name, path, group, ident, live = task
    from unittest.mock import patch
    engine = cached_engine(path)
    cache = pickle.loads((V3 / "cache" / f"{group}_v2" / f"{ident}.pkl").read_bytes())
    with database() as db:
        rows = list(decisions(db, ident))
    if len(rows) != len(cache):
        raise ValueError(f"Caché incompleta en {ident}")
    output, gaps = [], []
    for (fen, uci, previous), record in zip(rows, cache):
        board = chess.Board(fen)
        moves = list(board.legal_moves)
        last = chess.Move.from_uci(previous) if previous else None
        j = moves.index(chess.Move.from_uci(uci))
        if (fen, uci, previous, j) != (record["fen"], record["actual"], record["prev"], record["chosen"]):
            raise ValueError(f"Decisión mal alineada en {ident}")
        if not np.array_equal(candidates(board, moves, last), record["rows"]):
            raise ValueError(f"Rasgos de caché inconsistentes en {ident}")
        with patch("engine.personal.tactical_values", return_value=record["tactical"]), patch(
            "engine.probe.losses", return_value=record["loss"]):
            _, p, _ = engine.probabilities(board, previous=last)
        if live:
            _, fresh, _ = engine.probabilities(board, previous=last)
            gaps.append(float(np.max(np.abs(p - fresh))))
        output.append((p, j))
    return name, group, ident, output, gaps


@lru_cache(maxsize=3)
def cached_engine(path):
    return PersonalEngine(path)


def replay_scores():
    tasks = [(name, str(path), group, ident, i < 2)
             for name, path in MODELS.items()
             for group, ids in (("validation", RECENT_SPLITS["validation"]), ("foldc", fold_c()))
             for i, ident in enumerate(ids)]
    grouped, differences = defaultdict(list), defaultdict(list)
    games = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=8) as executor:
        for name, group, ident, observations, gaps in executor.map(replay_model, tasks, chunksize=4):
            grouped[(name, group)].extend(observations)
            differences[(name, group)].extend(gaps)
            games[group].setdefault(ident, {})[name] = observations
    results = {}
    for (name, group), items in grouped.items():
        probabilities, chosen = zip(*items)
        results.setdefault(group, {})[name] = history_metrics(probabilities, chosen)
        results[group][name]["live_max_absolute_difference"] = max(differences[(name, group)])
    rng = np.random.default_rng(3104)
    for group, data in games.items():
        rows = []
        for game in data.values():
            old, new = game["v3"], game["stage2"]
            rows.append([len(old),
                sum(q.argmax() == j for q, j in new) - sum(p.argmax() == j for p, j in old),
                sum(q[j] for q, j in new) - sum(p[j] for p, j in old)])
        sample = np.asarray(rows)[rng.integers(len(rows), size=(3000, len(rows)))].sum(axis=1)
        results[group]["paired_stage2_minus_v3"] = {
            key: np.quantile(sample[:, i] / sample[:, 0], [0.025, 0.975]).tolist()
            for i, key in enumerate(("top1_ci95", "mean_p_ci95"), 1)}
    results["hashes"] = {k: digest(p.read_bytes()) for k, p in {**MODELS, "active": ACTIVE}.items()}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["sources", "remote", "replay", "simulation"])
    part = parser.parse_args().part
    result = {"sources": local_sources, "remote": remote_sources,
              "replay": replay_scores, "simulation": audit_simulations}[part]()
    path = OUT / f"audit-{part}.json"
    write_json(path, result)
    print(path, flush=True)


if __name__ == "__main__":
    main()
