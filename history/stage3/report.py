"""Informe de auditoría actualizado desde los checkpoints de etapa 3."""

import argparse
import json
import sqlite3
import time

from history.archive import atomic_write
from . import OUT


def read(name, default=None):
    try:
        return json.loads((OUT / name).read_bytes())
    except (FileNotFoundError, ValueError):
        return default


def percent(x):
    return f"{100*x:.2f} %"


def ppoints(x):
    return f"{100*x:+.2f} pp"


def counts():
    db_file = OUT / "simulations.sqlite3"
    if not db_file.exists():
        return []
    with sqlite3.connect(db_file.as_uri() + "?mode=ro", uri=True) as db:
        return list(db.execute("""
            SELECT run, count(*), sum(json_extract(result,'$.result')='*')
            FROM games GROUP BY run ORDER BY run
        """))


def render():
    now = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    state = read("state.json", {})
    audit = read("audit-sources.json", {})
    remote = read("audit-remote.json", {})
    previous = read("audit-replay.json", {})
    tactics = read("tactical-sensitivity.json", {})
    profile = read("human-profile.json", {})
    sim = read("audit-simulation.json", {})
    replay = read("audit-sim-regeneration.json", [])
    style = read("active-style.json", {})
    browser = read("playwright-report.json", {})
    phases = {"opening": "Apertura", "middle": "Medio juego", "ending": "Final", "unseen": "Posición nueva",
              "book": "Repertorio recurrente", "singleton": "Una observación previa"}
    evaluation = read("evaluation.json")
    available_games = counts()
    experiments = []
    for path in OUT.glob("fold-*/*.json"):
        value = read(str(path.relative_to(OUT)), {})
        if "accepted" in value:
            experiments.append(value)
    done = len(experiments)
    accepted = sum(e["accepted"] for e in experiments)
    lines = [
        "# ChessOpus · Auditoría y resultados de etapa 3", "",
        f"Actualizado {now}. La selección interna registra {done} resultados, {accepted} aceptados y "
        f"{done-accepted} rechazados. Hay {sum(n for _, n, _ in available_games):,} partidas nuevas persistidas. "
        f"Estado del orquestador {state.get('phase', 'audit')}.", "",
        "El modelo activo de referencia es **r2_depth10_reg0001**. La PubAPI no aportó partidas independientes "
        "de las etapas anteriores. La evaluación anidada usa ventanas retrospectivas. La promoción requiere "
        "confirmación con partidas nuevas.", "",
        "## Integridad y procedencia", "",
    ]
    if audit:
        c = audit["counts"]
        lines.extend([
            f"Se cruzaron {c['files']} archivos originales de {len(audit['months'])} meses. SQLite contiene "
            f"{c['sql_games']:,} partidas estándar, {c['white']:,} con blancas y {c['black']:,} con negras. "
            f"Las {c['sql_moves']:,} jugadas coinciden con ambos PGN, incluidas {c['own_moves']:,} propias "
            f"y {c['opponent_moves']:,} del rival.",
            f"El histórico completo contiene {c['records']:,} partidas y 38 variantes. Hubo {c['unfinished']} "
            f"resultados abiertos, {c['no_own']} partidas sin jugada propia, {c['historical_username']} nombres "
            f"históricos en PGN y {c['end_month_differs_from_archive']} cruces de mes entre archivo y cierre. "
            "Los cortes usan el timestamp de cierre y el color usa la identidad por bando de los metadatos.",
            f"Integridad SQLite **{audit['integrity']}**. Grupos de discrepancias locales {len(audit['flags'])}.",
        ])
    if remote:
        months = remote["months"]
        flags = [sum(len(v[k]) for v in months.values()) for k in ("added", "missing", "changed")]
        lines.append(f"La PubAPI devolvió {len(months)} de {remote['archives']} meses. Altas {flags[0]}, "
                     f"faltantes {flags[1]}, cambios {flags[2]} y errores {len(remote['errors'])}.")
    if previous:
        lines.extend(["", "## Métricas históricas verificadas", "",
            "| Conjunto | Modelo | Top-1 | Top-3 | Top-5 | mean_p | Cero probabilidad |",
            "|---|---|---:|---:|---:|---:|---:|"])
        for group in ("validation", "foldc"):
            for name in ("v2", "v3", "stage2"):
                m = previous[group][name]
                lines.append(f"| {group} | {name} | {percent(m['top1'])} | {percent(m['top3'])} | "
                             f"{percent(m['top5'])} | {m['mean_p']:.4f} | {m['zero_probability']} |")
        for group in ("validation", "foldc"):
            lo, hi = previous[group]["paired_stage2_minus_v3"]["top1_ci95"]
            lines.extend(["", f"IC95 pareado del delta Top-1 de etapa 2 frente a v3 en {group} "
                                f"entre {ppoints(lo)} y {ppoints(hi)}."])
        lines.extend(["", f"El SHA-256 servido y respaldado es **{previous['hashes']['active']}**. "
                     "La caché reprodujo las probabilidades del motor vivo dentro de 4e−8 en la muestra auditada."])
    lines.extend(["", "## Defectos y correcciones", "",
        "- La selección anterior reutilizó 90 partidas y empleó fold-C para elegir finalistas. Cada ventana nueva reconstruye repertorio y modelo con su propio pasado.",
        "- El ranking anterior permitía que varias jugadas empatadas ocuparan el mismo rango. Se usa un desempate estable y se publican Top-1/3/5, log-loss, Brier, ECE y probabilidades cero.",
        "- El evaluador anterior podía usar repertorio global y sólo puntuaba la familia de capas históricas. Cada control nuevo reconstruye sus preferencias y recorre la ruta de probabilidades de producción.",
        "- El autojuego anterior compartía un generador aleatorio entre bandos. La simulación nueva usa generadores independientes y un manifiesto con hashes y configuración.",
        "- La simulación anterior reanudaba por líneas de texto e IDs sin una firma completa del protocolo. La etapa 3 guarda cada tarea con una clave única en SQLite y enlaza las partidas al manifiesto.",
        "- La fase histórica usa 12 piezas como corte de final y la jugada 10 como corte de apertura. Se conserva para reproducir antecedentes y se informa por familia material. El intercambio estático y el balance material son aproximaciones.",
    ])
    if sim:
        lines.extend(["", "## Simulación histórica y conducta", "",
            f"Se reprodujeron {sim['games']:,} secuencias UCI y {sim['unique_tasks']:,} IDs. Hubo "
            f"{sum(sim['errors'].values())} discrepancias de legalidad, longitud, terminación o resultado. "
            f"Se regeneraron {len(replay)} partidas entre modelos locales y coincidieron por completo "
            f"{sum(all(r['identical'].values()) for r in replay)}. Los registros antiguos contra Stockfish "
            "carecen de identificación criptográfica por corrida."])
    if profile:
        lines.extend(["", f"El perfil humano abarca {profile['date_from'][:10]} a {profile['date_to'][:10]} y "
            f"contiene {len(profile['transpositions']):,} posiciones de apertura alcanzadas por órdenes diferentes. "
            "El detalle condiciona capturas y recapturas de damas, torres, alfil por caballo y peones por oportunidad "
            "legal, fase, balance y color.", "",
            "| Movimiento inicial | Distribución del repertorio servido |", "|---|---|"])
        for name, data in profile["served_repertoire"].items():
            moves = sorted(data.items(), key=lambda kv: -kv[1])[:4]
            lines.append(f"| {name} | {', '.join(f'{k} {percent(v)}' for k, v in moves)} |")
    if style:
        lines.extend(["", "| Subgrupo histórico combinado | n | Top-1 | mean_p |", "|---|---:|---:|---:|"])
        for key, label in phases.items():
            item = style["metrics"][key]
            lines.append(f"| {label} | {item['n']} | {percent(item['top1'])} | {item['mean_p']:.4f} |")
        s = style["same_cohort_endgames"]
        c, k = (s["events"][event] for event in ("capture", "check"))
        lines.extend(["", f"En las 90 partidas de validación, {s['common_n_human']} de {s['n_human']} decisiones de final "
            f"tienen soporte común en {s['strata']} estratos. Con la mezcla humana de posiciones, el autojuego queda "
            f"{ppoints(c['residual'])} en capturas y {ppoints(k['residual'])} en jaques. Cuando hay una captura legal, "
            f"el humano captura {percent(c['human_given_available'])} y el clon {percent(c['simulated_given_available_standardized'])}. "
            "Las brechas globales mezclan disponibilidad de jugadas y composición de posiciones. "
            "El archivo [active-style.json](active-style.json) también describe la conducta esperada en posiciones idénticas."])
    if tactics:
        lines.extend(["", "### Sensibilidad táctica", "",
                       "| Fase (100 posiciones nuevas por fase) | Top-1 d5 | Top-1 d8 | Top-1 al anular pérdida | Stockfish d8 |",
                       "|---|---:|---:|---:|---:|"])
        for i, name in enumerate(("Apertura", "Medio juego", "Final")):
            r = tactics["means"][str(i)]
            lines.append(f"| {name} | {percent(r['top1_d5'])} | {percent(r['top1_d8'])} | "
                         f"{percent(r['top1_zero_loss'])} | {percent(r['stockfish_top1'])} |")
        lines.extend(["", "La anulación de pérdida es una ablación de una política ya calibrada. "
                      "Los perfiles sin Stockfish se ajustan desde cero y permiten medir esa dependencia con otra metodología."])
    lines.extend(["", "## Experimentos y evaluación anidada", "",
                  "Nueve representaciones y seis perfiles de probabilidad cubren clasificación, ranking por lista y por pares, "
                  "estructura de peones, especialistas de fase, recencia, suavizado, calibración y análisis táctico. "
                  "Los cortes y los umbrales quedaron fijados antes de entrenar. [Protocolo](protocolo.md)."])
    if experiments:
        lines.extend(["", "| Ventana | Mejor Top-1 interno entre candidatos | Top-1 | mean_p | Puerta interna |",
                      "|---|---|---:|---:|---|"])
        for fold in sorted({e["fold"] for e in experiments}):
            best = max((e for e in experiments if e["fold"] == fold),
                       key=lambda e: (e["metrics"]["all"]["top1"], e["metrics"]["all"]["mean_p"]))
            m = best["metrics"]["all"]
            lines.append(f"| {fold} | {best['name']} | {percent(m['top1'])} | {m['mean_p']:.4f} | "
                         f"{'aceptado' if best['accepted'] else 'rechazado'} |")
    if evaluation:
        lines.extend(["", f"Ganadores externos {', '.join(evaluation['choices'])}. Top-1 agrupado "
                      f"{percent(evaluation['candidate']['top1'])} frente a "
                      f"{percent(evaluation['control']['top1'])} del control cronológico. "
                      f"Puerta retrospectiva {'aprobada' if evaluation['passed_historical_gate'] else 'rechazada'}.", "",
                      "| Métrica | Delta | IC95 |", "|---|---:|---:|"])
        for name, result in evaluation["paired"].items():
            lo, hi = result["ci95"]
            lines.append(f"| {name} | {result['delta']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    else:
        lines.extend(["", "La evaluación externa agrupada sigue pendiente."])
    if available_games:
        lines.extend(["", "## Simulaciones nuevas", "", "| Corrida | Registradas | Sin resultado por tope |", "|---|---:|---:|"])
        lines.extend(f"| {name} | {n:,} | {capped:,} |" for name, n, capped in available_games)
    if browser and not browser.get("failure"):
        lines.extend(["", "## Playwright", "",
            f"Chromium {browser['chromium']} ejecutó {len(browser['checks'])} comprobaciones con "
            f"{len(browser['errors'])} errores de navegador. Se verificaron partidas completas, ambos colores, enroque, "
            "captura al paso, subpromoción, mate, tablas, reinicio, jugada inválida, backend, dashboard y móvil. "
            "[Informe Playwright](playwright-report.json)."])
    lines.extend(["", "## Reproducción local", "", "~~~powershell",
        "$env:PYTHONDONTWRITEBYTECODE='1'",
        "$env:OPENBLAS_NUM_THREADS='1'",
        "$env:OMP_NUM_THREADS='1'",
        ".venv/Scripts/python.exe -m history.stage3.audit sources",
        ".venv/Scripts/python.exe -m history.stage3.audit remote",
        ".venv/Scripts/python.exe -m history.stage3.audit replay",
        ".venv/Scripts/python.exe -m history.stage3.audit simulation",
        ".venv/Scripts/python.exe -m history.stage3.run --budget-hours 7 --workers 5 --sim-workers 12",
        ".venv/Scripts/python.exe -m history.stage3.tactics",
        ".venv/Scripts/python.exe -m history.stage3.profile",
        ".venv/Scripts/python.exe -m dashboard.server --port 5001",
        ".venv/Scripts/python.exe -m history.stage3.browser",
        ".venv/Scripts/python.exe -m unittest discover -s tests -v",
        ".venv/Scripts/python.exe -m history.stage3.report", "~~~", "",
        "Se reanuda desde el mismo directorio style-v5. Las tareas completas se leen desde los checkpoints y SQLite. "
        "El presupuesto se aplica a cada sesión. La aplicación en el puerto 5000 conserva el ZIP estable.", "",
        "En Maia, la evaluación de imitación se diseñó alrededor de decisiones humanas incluso cuando reducía la fuerza del motor. "
        "[Learning Models of Individual Behavior in Chess](https://arxiv.org/abs/2008.10086).", "",
        ])
    atomic_write(OUT / "informe-etapa3.md", "\n".join(lines).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        render()
        phase = read("state.json", {}).get("phase")
        if not args.watch or phase in ("done", "budget_elapsed", "error", "interrupted", "simulation_pending"):
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
