"""Informe breve de la versión jugable y sus artefactos reproducibles."""

import json
import sqlite3
from .archive import atomic_write, digest
from .importer import ROOT


def clone_report(root):
    validation = json.loads((root / "validation.json").read_bytes())
    quality = json.loads((root / "quality.json").read_bytes())
    fingerprint = digest((root / "clone.zip").read_bytes())
    if (
        validation["model_sha256"] != fingerprint
        or quality["model_sha256"] != fingerprint
    ):
        raise ValueError("Las métricas corresponden a otra versión del modelo")
    s = validation["split_sizes"]
    with sqlite3.connect(root / "history.sqlite3") as db:
        (games,) = db.execute("SELECT count(*) FROM games").fetchone()
        (own,) = db.execute("SELECT sum(own) FROM moves").fetchone()
        years = db.execute("""
            SELECT strftime('%Y', g.end_time, 'unixepoch'),
                   sum(a.own), sum(a.own AND a.san='d4'),
                   count(*) FILTER (WHERE b.own AND a.san='e4'),
                   count(*) FILTER (WHERE b.own AND a.san='e4' AND b.san='c6'),
                   count(*) FILTER (WHERE b.own AND a.san='e4' AND b.san='c5')
            FROM games g JOIN moves a ON a.game_id=g.id AND a.ply=1
            LEFT JOIN moves b ON b.game_id=g.id AND b.ply=2
            GROUP BY 1 ORDER BY 1
        """).fetchall()
    g = validation["groups"]
    q = quality["summary"]
    report = f"""# ChessOpus · clon de nk_martin

Se archivaron {games} partidas estándar y {own} jugadas personales. Entrenamiento, calibración y validación usan partidas completas, ordenadas por fecha de finalización y sin identificadores compartidos. Se usaron {s["train"]} partidas para aprender el repertorio y ordenar las jugadas, {s["calibration"]} para ajustar el muestreo y el perfil de errores y {s["validation"]} para validar. Se excluyeron del aprendizaje las partidas sin resultado o sin decisiones personales.

| Validación | Decisiones | Primera opción | Entre las tres | Coincidencia esperada al jugar |
|---|---:|---:|---:|---:|
"""
    for k, label in [
        ("all", "Total"),
        ("opening", "Apertura"),
        ("middle", "Medio juego"),
        ("ending", "Final"),
        ("unseen", "Posición inédita"),
        ("repertoire", "Repertorio repetido"),
        ("white", "Blancas"),
        ("black", "Negras"),
    ]:
        row = g[k]
        report += f"| {label} | {row['n']} | {row['top1']:.1%} | {row['top3']:.1%} | {row['sample_match']:.1%} |\n"
    report += f"""
Con dos o más observaciones de una posición, la probabilidad de cada jugada es su frecuencia personal en entrenamiento. En posiciones inéditas, el modelo considera tus elecciones entre todas las jugadas legales, incluidos el desarrollo, la actividad del rey, los ataques, las capturas y la estructura de peones. La tolerancia a una jugada inferior se ajustó con tus decisiones en {json.loads((root / "risk.json").read_bytes())["calibration_positions"]} posiciones de calibración. Stockfish 19 mide consecuencias a profundidad 5. El clon sortea la respuesta según probabilidades personales.

En {quality["n"]} posiciones de partidas reservadas, la evaluación a profundidad {quality["depth"]} encontró pérdidas de al menos dos peones en {q["blunder"]["human"]:.1%} de tus jugadas y una frecuencia esperada de {q["blunder"]["clone"]:.1%} para el clon. La pérdida media fue de {q["mean_cp"]["human"]:.1f} y {q["mean_cp"]["clone"]:.1f} centipeones, respectivamente. En la segunda muestra de {quality["replication"]["n"]} partidas distintas las frecuencias de errores graves fueron {quality["replication"]["summary"]["blunder"]["human"]:.1%} y {quality["replication"]["summary"]["blunder"]["clone"]:.1%}.

En las {g["actual_loss_100cp"]["n"]} posiciones en que tu jugada perdió al menos un peón a profundidad 5, el clon le asignó en promedio {g["actual_loss_100cp"]["sample_match"]:.1%} de probabilidad. La frecuencia de desarrollo fue {validation["rates"]["development"]["human"]:.1%} en tu juego y {validation["rates"]["development"]["clone"]:.1%} en el clon.

## Evolución de las primeras jugadas

Cada fracción cuenta tus elecciones sobre las ocasiones que tuviste ese año. El repertorio del clon combina las épocas del conjunto de entrenamiento.

| Año | 1.d4 con blancas | 1...c6 ante e4 | 1...c5 ante e4 |
|---|---:|---:|---:|
"""
    for year, white, d4, e4, c6, c5 in years:
        cells = [f"{n}/{total} ({n/total:.1%})" if total else "—"
                 for n, total in ((d4, white), (c6, e4), (c5, e4))]
        report += f"| {year} | " + " | ".join(cells) + " |\n"
    match_path = root / "match.json"
    if match_path.exists():
        match = json.loads(match_path.read_bytes())
        if match["model_sha256"] == fingerprint:
            estimate = match["local_elo_estimate"]
            strength = (f"El rendimiento equivale a **{estimate:.0f} Elo** en estas condiciones."
                        if estimate is not None else "El puntaje extremo impide una estimación finita.")
            report += f"""
## Fuerza en partidas completas

En {len(match["games"])} partidas desde la posición inicial, alternando colores, el clon logró {match["wins"]} victorias, {match["draws"]} tablas y {match["losses"]} derrotas ({match["score"]:.1%} de los puntos) frente a {match["opponent"]} configurado a {match["uci_elo"]} Elo y {match["nodes_per_opponent_move"]} nodos por jugada. {strength} La estimación depende del rival y de ese presupuesto de búsqueda. La escala de Chess.com requiere una calibración propia. [Partidas y resultados](match.json)
"""
    report += f"""

Para jugar, abrí el lanzador de Windows y elegí tu color. El modelo cargado está en [clone.zip](clone.zip). Los [PGN originales](pgn/), la [base SQLite](history.sqlite3), los [grupos de partidas](splits.json), el [perfil del historial](historial.md), las [métricas de imitación](validation.json) y la [auditoría de errores](quality.json) permiten continuar desde esta versión. Identificador SHA-256 del modelo: `{fingerprint}`.
"""
    atomic_write(root / "informe.md", report.encode())


if __name__ == "__main__":
    clone_report(ROOT)
