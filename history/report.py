"""Estadísticas completas y perfil descriptivo del archivo personal."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from statistics import mean
from .archive import atomic_write, write_json


def date(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()


def rating_stats(values):
    return {
        "n": len(values),
        "first": values[0],
        "last": values[-1],
        "min": min(values),
        "max": max(values),
        "mean": round(mean(values), 1),
    }


def history_report(db, root):
    distribution = {
        k: defaultdict(Counter)
        for k in ("color", "mode", "control", "opening", "color_opening", "eco")
    }
    ratings, monthly = defaultdict(list), defaultdict(list)
    totals, ends = Counter(), []
    for end, color, mode, control, opening, eco, result, rated, rating in db.execute("""
        SELECT end_time,color,mode,control,opening,eco,result,rated,rating FROM games ORDER BY end_time,id"""):
        ends.append(end)
        totals[result] += 1
        for key, value in zip(
            distribution, (color, mode, control, opening, color + "/" + opening, eco)
        ):
            distribution[key][value][result] += 1
        if rated and rating is not None and result != "unfinished":
            ratings[mode].append(rating)
            monthly[mode + "/" + date(end)[:7]].append(rating)
    starts = Counter(
        dict(
            db.execute(
                "SELECT san,count(*) FROM moves WHERE ply=1 AND own GROUP BY san"
            )
        )
    )
    replies = defaultdict(Counter)
    for (
        first,
        reply,
        n,
    ) in db.execute("""SELECT a.san,b.san,count(*) FROM moves a JOIN moves b
        ON a.game_id=b.game_id AND a.ply=1 AND b.ply=2 WHERE b.own GROUP BY a.san,b.san"""):
        replies[first][reply] = n
    own, rival = db.execute("SELECT sum(own),sum(1-own) FROM moves").fetchone()
    archives, records, variants = db.execute(
        "SELECT count(*),sum(records),sum(variants) FROM archives"
    ).fetchone()
    stats = {
        "first_finish_utc": date(min(ends)),
        "last_finish_utc": date(max(ends)),
        "archives": archives,
        "records": records,
        "variants": variants,
        "standard": len(ends),
        "duplicate_standard_records": records - variants - len(ends),
        "own_moves": own,
        "opponent_moves": rival,
        "results": totals,
        "by": distribution,
        "rating": {k: rating_stats(v) for k, v in ratings.items()},
        "rating_monthly": {k: rating_stats(v) for k, v in monthly.items()},
        "first_white": starts,
        "black_replies": replies,
    }
    write_json(root / "statistics.json", stats)
    text = [
        "# Historial y estilo preliminar de nk_martin",
        "",
        f"Entre {date(min(ends))} y {date(max(ends))} (finalización UTC), la API publicó {records} registros en {archives} meses. "
        f"El historial incluye {len(ends)} partidas estándar únicas, {own} movimientos personales y {rival} del rival. "
        f"Se archivaron también {variants} partidas de variantes. Las partidas sin resultado se conservan.",
        "",
        "## Resultados por color y ritmo",
        "",
        "| Grupo | Partidas | Victorias | Tablas | Derrotas | Sin resultado |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, v in [
        ("Total", totals),
        *distribution["color"].items(),
        *distribution["mode"].items(),
    ]:
        text.append(
            f"| {label} | {v.total()} | {v['win']} | {v['draw']} | {v['loss']} | {v['unfinished']} |"
        )
    text.extend(
        [
            "",
            "## Rating de Chess.com",
            "",
            "Solo partidas puntuadas con resultado, en orden de finalización.",
            "",
            "| Ritmo | Primera | Última | Mínima | Máxima | Media |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for mode, values in sorted(ratings.items()):
        r = rating_stats(values)
        text.append(
            f"| {mode} | {r['first']} | {r['last']} | {r['min']} | {r['max']} | {r['mean']} |"
        )
    text.extend(["", "## Preferencias observadas", ""])

    def common(counter):
        return ", ".join(
            f"**{m}** ({n}/{counter.total()}, {100 * n / counter.total():.1f} %)"
            for m, n in counter.most_common(3)
        )

    text.append(
        "Con blancas, tus primeras jugadas más frecuentes fueron "
        + common(starts)
        + "."
    )
    for first, counts in sorted(replies.items(), key=lambda item: -item[1].total())[:4]:
        text.extend(
            ["", f"Con negras, ante **1.{first}** elegiste " + common(counts) + "."]
        )
    text.extend(
        [
            "",
            "## Aperturas más frecuentes por color",
            "",
            "La etiqueta de Chess.com resume la línea jugada por ambos. Las preferencias anteriores cuentan exclusivamente tu elección.",
            "",
            "| Color | Apertura | Partidas | Victorias | Tablas | Derrotas |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for color in ("white", "black"):
        groups = [
            (k.split("/", 1)[1], v)
            for k, v in distribution["color_opening"].items()
            if k.startswith(color + "/")
        ]
        for opening, v in sorted(groups, key=lambda pair: -pair[1].total())[:6]:
            text.append(
                f"| {color} | {opening.replace('-', ' ')} | {v.total()} | {v['win']} | {v['draw']} | {v['loss']} |"
            )
    text.extend(
        [
            "",
            "El detalle completo de aperturas, códigos ECO, controles de tiempo y evolución mensual del rating está en [statistics.json](statistics.json).",
            "",
            "Fuente: [archivos públicos de nk_martin](https://api.chess.com/pub/player/nk_martin/games/archives).",
        ]
    )
    atomic_write(root / "historial.md", ("\n".join(text) + "\n").encode())
