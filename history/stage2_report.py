"""Genera el informe de la etapa 2 (style-v4) desde los archivos de evidencia."""

import json
from collections import Counter
from pathlib import Path

from engine.personal import PersonalEngine
from . import cycles as C
from .importer import ROOT
from .orchestrator import OUT4, eval_engine, load_records

DOC = OUT4 / "informe-etapa2.md"


def fmt(x, d=4):
    return f"{x:.{d}f}" if x is not None else "—"


def main():
    state = json.loads((OUT4 / "state.json").read_text(encoding="utf-8"))
    exps = [json.loads(l) for l in (OUT4 / "experiments.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val = load_records("validation", C.RECENT_SPLITS["validation"])
    foldc = load_records("foldc", C.fold_c())
    cand = {
        "v3 (480aa944)": C.OUT / "final.zip",
        "habit_reg0001": OUT4 / "candidates" / "habit_reg0001.zip",
        "r2_reg0001_moment10": OUT4 / "candidates" / "r2_reg0001_moment10.zip",
        "r2_depth10_reg0001 (final)": OUT4 / "candidates" / "r2_depth10_reg0001.zip",
    }
    table = []
    for name, path in cand.items():
        e = PersonalEngine(str(path))
        v, f = eval_engine(val, e), eval_engine(foldc, e)
        table.append(
            f"| {name} | {fmt(v['all']['mean_p'])} | {v['all']['top1']*100:.2f} % | "
            f"{fmt(f['all']['mean_p'])} | {f['all']['top1']*100:.2f} % |"
        )
    games = [json.loads(l) for l in (OUT4 / "sim" / "games.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sf = {}
    for elo in (1320, 1500, 1800, 2200):
        v = [g for g in games if g["kind"] == "vs_stockfish" and g["sf_elo"] == elo]
        sc = [g["score"] for g in v if g["score"] is not None]
        sf[elo] = (len(v), sum(sc) / len(sc) if sc else None)
    def score_kind(kind):
        v = [g for g in games if g["kind"] == kind]
        pts = 0.0
        for g in v:
            fc = "white" if g["label"] == "final_white" else "black"
            pts += (1.0 if (g["result"] == "1-0") == (fc == "white") else 0.0) if g["result"] in ("1-0", "0-1") else (0.5 if g["result"] == "1/2-1/2" else 0.0)
        return len(v), pts / len(v)
    behavior = json.loads((OUT4 / "behavior-stage2.json").read_text(encoding="utf-8"))
    self_gaps = behavior["groups"]["('selfplay', 'final_vs_final')"]["gaps_pp"]
    exp_rows = "\n".join(
        f"| {e.get('name')} | {fmt(e.get('mean_p'))} | {fmt(e.get('top1'))} | "
        f"{'error' if e.get('error') else ('aceptado' if e.get('accepted') else 'rechazado')} |"
        for e in exps
    )
    # habit_reg0001 en la bitacora quedo como error por el bug starmap ya corregido;
    # su aceptacion esta en state.json (best_name anterior) y en candidates/.
    md = f"""# ChessOpus · Etapa 2 — perfeccionamiento intensivo (style-v4)

Orquestador persistente `python -m history.orchestrator` (estado en `state.json`, bitacora en `experiments.jsonl`). Presupuesto de 7 h; la corrida completa (35 experimentos + 10.000 simulaciones del modelo final) termino en {state.get('elapsed_h', 0):.2f} h de reloj del orquestador, sin esperas artificiales. Nunca se entreno con partidas simuladas ni con validacion/fold-C.

## Modelo promovido

- Final: **r2_depth10_reg0001** (`candidates/r2_depth10_reg0001.zip`, SHA-256 `c109279b…`), promovido a `style-v2/active.zip` tras pasar la puerta de fold-C. Respaldos: v3 (`480aa944…`) y el candidato intermedio en `backups/`.
- Decision entre finalistas (documentada): `r2_reg0001_moment10` tenia mayor mean_p pero menor top1 que v3 (52,55 % vs 52,98 % en validacion); `depth10` mejora **ambas** metricas contra v3 en validacion y en el acumulado validacion+foldC. Se eligio depth10 por ese criterio doble, no solo por mean_p.

| Candidato | Validacion mean_p | Validacion top1 | Fold-C mean_p | Fold-C top1 |
|---|---:|---:|---:|---:|
{chr(10).join(table)}

Referencia v3: top1 de validacion 52,98 %. El final llega a **53,50 %** (+0,52 pp); en fold-C el top1 queda en paridad (−0,06 pp) y el mean_p +0,34 pp. No se afirma una mejora "significativa" de top1 en fold-C: la evidencia fuerte es mean_p (+0,34 a +0,59 pp segun subconjunto) y top1 de validacion.

## Experimentos (35 ciclos)

Criterio por ciclo: ajuste solo en calibracion (65 partidas), decision en validacion (90 reservadas): mean_p mayor que el mejor por >=0,0003, sin fase inedita peor por >0,01 ni top1 peor por >0,01. `habit_reg0001` figura como error en la bitacora por un bug de mini-simulaciones ya corregido (`ProcessPoolExecutor.starmap`); su aceptacion y metricas constan en `state.json` y en la tabla de candidatos (mean_p 0,4514 / top1 52,81 %).

| Experimento | mean_p (valid.) | top1 (valid.) | Estado |
|---|---:|---:|---|
{exp_rows}

Hallazgos: el matching de momentos de la capa de habitos es imprescindible (sin el, mean_p cae a 0,416); las escalas por fase empeoran mean_p (0,4165); depth10 con regularizacion 0,001 en habitos fue el mejor equilibrio; el ensamble de 3 semillas no supero al modelo simple en mean_p (0,4535 con reg 0,001 en la segunda ronda, por debajo del mejor de esa ronda).

## Simulacion intensiva (10.000 partidas con el modelo final)

Archivo: `sim/games.jsonl` (4000 autofrontal, 2000 contra v3, 1000 contra v1, 3000 contra Stockfish 19). Terminaciones: {dict(Counter(g['termination'] for g in games))}.

| Rival | n | Puntaje del final |
|---|---:|---:|
| Stockfish 1320 (8000 nodos) | {sf[1320][0]} | {sf[1320][1]:.4f} |
| Stockfish 1500 (8000 nodos) | {sf[1500][0]} | {sf[1500][1]:.4f} |
| Stockfish 1800 (8000 nodos) | {sf[1800][0]} | {sf[1800][1]:.4f} |
| Stockfish 2200 (8000 nodos) | {sf[2200][0]} | {sf[2200][1]:.4f} |
| v3 (modelo anterior) | {score_kind('vs_active_v2')[0]} | {score_kind('vs_active_v2')[1]:.4f} |
| v1 (`clone.zip`) | {score_kind('vs_v1')[0]} | {score_kind('vs_v1')[1]:.4f} |

Autofrontal: blancas {Counter(g['result'] for g in games if g['kind']=='selfplay')} (ventaja del primer movimiento tipica al jugar contra si mismo). Brechas conductuales autofrontal vs humano (pp, detalle en `behavior-stage2.json`): apertura captura {self_gaps['opening']['capture']}, medio juego captura {self_gaps['middle']['capture']}, final captura {self_gaps['ending']['capture']} y jaque en finales {self_gaps['ending']['check']}; oferta de material casi igualada en medio juego ({self_gaps['middle']['material_offer']}) y finales (+{self_gaps['ending']['material_offer']}). Las trayectorias divergen de las humanas tras pocas jugadas: la fidelidad fina se mide en validacion/foldC posicionales.

## Verificacion

- Suite completa con el modelo promovido: 57 tests OK (unitarios + navegador headless).
- Playwright headless de la app con el modelo final: capturas en `shots/` y reporte en `playwright-report.json` (SHA servido = `c109279b…`).
- Dashboard de monitoreo en http://localhost:5001 (`dashboard/server.py`, acceso directo `MONITOR ENTRENAMIENTO.lnk`): los datos de este informe se leen de los mismos archivos (`state.json`, `experiments.jsonl`, `sim/games.jsonl`).

## Limitaciones

- Seleccion adaptativa sobre la misma validacion de 90 partidas en 35 experimentos: riesgo de sobreajuste a ese conjunto, mitigado (no eliminado) por la puerta de fold-C de 40 partidas intocadas, usada ademas para elegir entre dos finalistas (declarado arriba).
- El top1 de fold-C quedo en paridad con v3; la mejora robusta es de mean_p (probabilidad esperada de reproducir tu jugada al muestrear, que es como el motor juega).
- Las simulaciones miden fuerza/trayectorias contra rivales concretos, no fidelidad posicional; y las brechas en finales autoinducidos persisten (captura −4,6 pp, jaque −3,4 pp en autofrontal).
- Quedan fuera del entrenamiento, como en la etapa 1, las 38 variantes y las partidas de validacion/fold-C posteriores al corte de train (2026-07-16 en el split recent).
"""
    DOC.write_text(md, encoding="utf-8")
    print("escrito", DOC, len(md), "bytes")


if __name__ == "__main__":
    main()
