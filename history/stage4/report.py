"""Informe de etapa 4 regenerado desde checkpoints de style-v6."""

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


def sim_counts():
    db_file = OUT / "simulations.sqlite3"
    if not db_file.exists():
        return []
    with sqlite3.connect(db_file.as_uri() + "?mode=ro", uri=True) as db:
        return list(db.execute("SELECT run, count(*) FROM games GROUP BY run ORDER BY run"))


def render():
    now = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    state = read("state.json", {})
    evaluation = read("evaluation.json")
    experiments = []
    for path in sorted(OUT.glob("fold-*/*.json")):
        value = read(str(path.relative_to(OUT)), {})
        if isinstance(value, dict) and "accepted" in value and "metrics" in value:
            experiments.append(value)
    primary = [e for e in experiments if e.get("top1_w") == 4]
    lines = [
        "# ChessOpus · Etapa 4 — corrección metodológica",
        "",
        f"Actualizado {now}. Fase del orquestador: **{state.get('phase', 'preparación')}**. "
        f"Experimentos primarios (w=4): {len(primary)} registrados, "
        f"{sum(1 for e in primary if e.get('accepted'))} aceptados. "
        f"Simulaciones persistidas: {sum(n for _, n in sim_counts()):,}. "
        "El modelo estable de etapa 2 sigue activo; ningún candidato se promueve sin "
        "confirmación en partidas independientes futuras.",
        "",
        "## Diseño (congelado en protocol.json)",
        "",
        "- Mismas tres ventanas cronológicas retrospectivas de la etapa 3 (comparabilidad). Las 4 partidas "
        "nuevas del 13-12-2026 quedan fuera de todo entrenamiento como holdout independiente.",
        "- Corrección central: control y candidatos comparten la pila de producción con capa de hábitos "
        "(objetivo con recompensa a mean_p y momentos). Primario `top1_w=4`; `top1_w=8` exploratorio.",
        "- Árboles CatBoost reutilizados desde la etapa 3 por fold (entrenados solo con el prefijo de cada "
        "ventana; sin refit en etapa 4). Se comparan 9 representaciones × 6 perfiles por ventana.",
        "",
        "## Selección interna por ventana",
        "",
    ]
    if primary:
        lines.extend(["| Ventana | Mejor Top-1 primario | Top-1 | mean_p | log-loss | Puerta |",
                      "|---|---:|---:|---:|---:|---|"])
        for fold in sorted({e["fold"] for e in primary}):
            grupo = [e for e in primary if e["fold"] == fold]
            best = max(grupo, key=lambda e: (e["metrics"]["all"]["top1"], e["metrics"]["all"]["mean_p"]))
            m = best["metrics"]["all"]
            lines.append(f"| {fold} | {best['name']} | {percent(m['top1'])} | {m['mean_p']:.4f} | "
                         f"{m['log_loss']:.4f} | {'aceptado' if best['accepted'] else 'rechazado'} |")
    else:
        lines.append("Sin experimentos primarios todavía.")
    if evaluation:
        c, k = evaluation["candidate"], evaluation["control"]
        lines.extend(["", "## Evaluación externa retrospectiva", "",
                      f"Ganadores primarios: {', '.join(evaluation['choices'])}. "
                      f"Top-1 agrupado {percent(c['top1'])} frente a {percent(k['top1'])} del control. "
                      f"Puerta retrospectiva {'aprobada' if evaluation['passed_historical_gate'] else 'rechazada'}. "
                      "Es retrospectiva (mismos cortes que la etapa 3), no confirmación independiente.", "",
                      "| Métrica | Delta | IC95 |", "|---|---:|---:|"])
        for name, result in evaluation["paired"].items():
            lo, hi = result["ci95"]
            lines.append(f"| {name} | {result['delta']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    counts = sim_counts()
    if counts:
        lines.extend(["", "## Simulaciones de etapa 4", "", "| Corrida | Registradas |", "|---|---:|"])
        lines.extend(f"| {name} | {n:,} |" for name, n in counts)
    lines.extend(["", "## Reproducción y reanudación", "", "~~~powershell",
                  ".venv/Scripts/python.exe -u -m history.stage4.run --budget-hours 10 --workers 5 --sim-workers 12",
                  ".venv/Scripts/python.exe -u -m history.stage4.report",
                  ".venv/Scripts/python.exe -m unittest tests.test_stage4 -v", "~~~", "",
                  "El orquestador es reanudable: salta checkpoints JSON y tareas ya persistidas en SQLite. "
                  "La promoción de un modelo exige, además, confirmación en partidas nuevas independientes."])
    atomic_write(OUT / "informe-etapa4.md", "\n".join(lines).encode())
    return lines


def main():
    render()
    print("informe-etapa4.md actualizado")


if __name__ == "__main__":
    main()
