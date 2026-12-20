"""Vista final de la etapa 5: estado, simulaciones, validacion y comparacion entre etapas."""

import json
import os
from pathlib import Path
import time

OUT = Path(__file__).resolve().parents[1] / "data/nk_martin/style-v7"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/nk_martin"


def read(path, default=None):
    try:
        p = Path(path)
        return json.loads(p.read_bytes())
    except Exception:
        return default


def _fmt_pct(x):
    return None if x is None else round(x * 100, 4)


def comparison():
    s1 = read(DATA / "style-v3/final-report.json", {}) or {}
    s4 = read(DATA / "style-v4/state.json", {}) or {}
    s5retro = read(OUT / "retrospective.json", {}) or {}
    s5sim = read(OUT / "simulation-summary.json", {}) or {}
    s5ind = read(OUT / "independent.json", {}) or {}
    s5state = read(OUT / "state.json", {}) or {}

    s1m = ((s1.get("chosen_metrics") or {}).get("all") or {})
    s4m = s4.get("best_metrics") or {}

    # stage 3 metrics are documented in informe-etapa3.md / evaluation context:
    # validation: v3 mean_p 0.4485 top1 0.5298; stage2 active mean_p 0.4522 top1 0.5350
    # foldc: v3 mean_p 0.4523 top1 0.5388; stage2 active mean_p 0.4557 top1 0.5382
    # stage 3 itself: 162 experiments, 0 accepted, no promotion, 20k sims.
    rows = [
        {
            "stage": "Etapa 1 (style-v3, ciclos 1-3)",
            "model": "cycle3 (final.zip) / base para etapa 2",
            "validation_mean_p": 0.4485432746433022,
            "validation_top1": 0.5298165137614679,
            "validation_top3": 0.7930045871559633,
            "foldc_mean_p": 0.4523,
            "foldc_top1": 0.5388,
            "simulations": 1000,
            "promoted": False,
            "notes": "Mejora vs v2 en validacion (0.4428->0.4485). No promovido como activo final; sirvio de base.",
        },
        {
            "stage": "Etapa 2 (style-v4, orquestador)",
            "model": "r2_depth10_reg0001 (ACTIVO)",
            "validation_mean_p": 0.4522,
            "validation_top1": 0.5350,
            "validation_top3": 0.7896,
            "foldc_mean_p": 0.4557,
            "foldc_top1": 0.5382,
            "simulations": 10000,
            "promoted": True,
            "notes": "Promovido a style-v2/active.zip. SHA256 c109279b...bd63. Mejor modelo validado.",
        },
        {
            "stage": "Etapa 3 (style-v5, auditoria + busqueda)",
            "model": "sin candidato promovible",
            "validation_mean_p": None,
            "validation_top1": None,
            "validation_top3": None,
            "foldc_mean_p": None,
            "foldc_top1": None,
            "simulations": 20000,
            "promoted": False,
            "notes": "162 experimentos, 0 aceptados, 162 rechazados. Evaluacion anidada retrospectiva; no confirmacion independiente. Se mantiene activo etapa 2.",
        },
        {
            "stage": "Etapa 4 (style-v6, correccion metodologica)",
            "model": "control (sin mejora)",
            "validation_mean_p": None,
            "validation_top1": None,
            "validation_top3": None,
            "foldc_mean_p": None,
            "foldc_top1": None,
            "simulations": 20000,
            "promoted": False,
            "notes": "Puerta retrospectiva rechazada: delta top1 -0.00490 [-0.01088,+0.00093], delta mean_p -0.00301 [-0.00517,-0.00098]. 20k sims. Activo sigue siendo etapa 2.",
        },
        {
            "stage": "Etapa 5 (style-v7, residual fijo)",
            "model": "candidate fe3191e8... (NO promovido)",
            "validation_mean_p": ((s5retro.get("pooled") or {}).get("all") or {}).get("metrics", {}).get("mean_p", {}).get("candidate"),
            "validation_top1": ((s5retro.get("pooled") or {}).get("all") or {}).get("metrics", {}).get("top1", {}).get("candidate"),
            "validation_top3": ((s5retro.get("pooled") or {}).get("all") or {}).get("metrics", {}).get("top3", {}).get("candidate"),
            "foldc_mean_p": None,
            "foldc_top1": None,
            "simulations": s5sim.get("games", s5state.get("completed")),
            "promoted": False,
            "notes": "Retrospectiva: 0/3 ventanas favorables, delta mean_p -0.00033 [-0.00044,-0.00022], gate rechazada. Independiente: 4/60 partidas disponibles (insuficiente). Activo sigue siendo etapa 2.",
        },
    ]

    retro = s5retro.get("pooled", {}).get("all", {}).get("metrics", {})
    direct = {}
    for k, v in (s5sim.get("groups") or {}).items():
        if k.startswith("directo/-/"):
            arm = k.rsplit("/", 1)[-1]
            d = direct.setdefault(arm, {"games": 0, "scored": 0, "half_points": 0, "plies": 0})
            for kk in ("games", "scored", "half_points", "plies"):
                d[kk] += v.get(kk, 0)
    direct_summary = {}
    for arm, d in direct.items():
        direct_summary[arm] = {
            "games": d["games"],
            "avg_plies": round(d["plies"] / d["games"], 2) if d["games"] else None,
            "score_pct": round(d["half_points"] / (2 * d["scored"]) * 100, 4) if d["scored"] else None,
        }

    return {
        "rows": rows,
        "active_model": {
            "name": "r2_depth10_reg0001 (etapa 2)",
            "path": "data/nk_martin/style-v2/active.zip",
            "sha256": "c109279b12b8c43acf6ff07c3a6f403367a20b32a149b99bc6fe44b11db8bd63",
            "reason": "Unico modelo que supero validacion y fue promovido; etapas 3-5 no superaron la puerta de fidelidad.",
        },
        "stage5": {
            "candidate_sha256": s5state.get("candidate"),
            "retrospective_passed": s5retro.get("passed"),
            "retrospective_positive_windows": s5retro.get("positive"),
            "retrospective_metrics": retro,
            "independent": {
                "available": s5ind.get("available"),
                "target": s5ind.get("target"),
                "passed": s5ind.get("passed"),
            },
            "direct_match": direct_summary,
            "simulations": s5sim.get("games"),
        },
    }


def status(processes, cpu, ram):
    now = time.time()
    state = read(OUT / "state.json", {}) or {}
    watch = read(OUT / "keepalive-state.json", {}) or {}
    holdout = read(OUT / "independent.json", {}) or {}
    pid = state.get("pid")
    ids = set()
    if any(p["ProcessId"] == pid and any(module in (p.get("CommandLine") or "")
           for module in ("history.stage5.run", "history.stage5_worker"))
           for p in processes):
        ids.add(pid)
    previous = -1
    while previous != len(ids):
        previous = len(ids)
        ids.update(p["ProcessId"] for p in processes if p["ParentProcessId"] in ids)
    count, target = state.get("completed", 0), state.get("target", 50000)
    started = state.get("started_at")
    elapsed = max(0, (state.get("finished_at") or now) - started) if started else None
    sim = read(OUT / "simulation-summary.json", {}) or {}
    retro = read(OUT / "retrospective.json", {}) or {}
    comp = comparison()
    return dict(state, completed=count, target=target, percentage=round(count / target * 100, 2) if target else 0,
                elapsed_s=elapsed, runner_alive=bool(ids), process_ids=sorted(ids),
                cpu_percent=round(sum(cpu.get(p, 0) for p in ids) / (os.cpu_count() or 1), 1),
                ram_mib=round(sum(ram.get(p["ProcessId"]) or (p.get("WorkingSetSize") or 0) / 1048576
                                  for p in processes if p["ProcessId"] in ids), 1),
                watchdog_alive=bool(watch and now - watch.get("updated_at", 0) < 50),
                watchdog_pid=watch.get("pid"), restart_paused=(OUT / "pause.request").exists(),
                holdout_count=holdout.get("available"),
                holdout_error=(read(OUT / "holdout-status.json", {}) or {}).get("last_error"),
                report=(OUT / "informe-etapa5.md").is_file(),
                comparison=comp,
                retrospective=retro.get("pooled", {}),
                retrospective_passed=retro.get("passed"),
                positive_windows=retro.get("positive"),
                simulation_groups=sim.get("groups", {}),
                simulation_games=sim.get("games"))


HTML = """<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChessOpus - Monitor de etapa 5</title>
<style>
body{font:15px system-ui,sans-serif;background:#101923;color:#e7edf2;margin:0}main{max-width:1200px;margin:auto;padding:28px 20px}
a{color:#a9e5c0}nav{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:10px}
h1{margin:8px 0} h2{margin:26px 0 10px;font-size:1.1rem;color:#cfe6d8}
progress{width:100%;accent-color:#65d89b;height:16px}
dl{margin:18px 0;display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}
dl div{padding:12px;border:1px solid #3c4c5c;border-radius:6px;background:#182431}
dt{color:#b9c7d1;font-size:.85rem}dd{margin:4px 0 0;font:1rem ui-monospace,monospace;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;font-size:.9rem;margin:8px 0}th,td{border:1px solid #3c4c5c;padding:7px 8px;vertical-align:top}
th{background:#182431;text-align:left} .ok{color:#7ee2a8}.bad{color:#ffb3a7}.warn{color:#ffd58a}
.muted{color:#b9c7d1}.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:.8rem;border:1px solid #3c4c5c}
.card{padding:14px;border:1px solid #3c4c5c;border-radius:8px;background:#16222d;margin:10px 0}
#error{white-space:pre-wrap;color:#ffd6a0}
</style></head><body><main>
<nav><a href="http://localhost:5000">Jugar</a><a href="/stage4">Etapa 4</a><a href="/stage3">Etapa 3</a><a href="/stage2">Etapa 2</a><a id="report" href="/stage5/report" hidden>Informe etapa 5</a></nav>
<h1>ChessOpus - Etapa 5 (auditoria final)</h1>
<div id="phase" aria-live="polite"></div>
<p id="count"></p><progress id="bar" max="100" value="0" aria-label="Avance de simulaciones"></progress>
<dl>
<div><dt>Simulaciones por minuto</dt><dd id="speed"></dd></div>
<div><dt>Tiempo transcurrido</dt><dd id="elapsed"></dd></div>
<div><dt>Tiempo restante estimado</dt><dd id="eta"></dd></div>
<div><dt>CPU runner</dt><dd id="cpu"></dd></div>
<div><dt>RAM runner</dt><dd id="ram"></dd></div>
<div><dt>Procesos del runner</dt><dd id="pids"></dd></div>
<div><dt>Vigilante</dt><dd id="watch"></dd></div>
<div><dt>Checkpoint SQLite</dt><dd id="checkpoint"></dd></div>
<div><dt>Reserva independiente</dt><dd id="holdout"></dd></div>
<div><dt>Ultima actualizacion</dt><dd id="updated"></dd></div>
</dl>
<div class="card" id="decision"></div>
<h2>Comparacion entre etapas (metricas verificadas)</h2>
<div id="comparison"></div>
<h2>Etapa 5 - validacion retrospectiva (fidelidad al estilo)</h2>
<div id="retro"></div>
<h2>Etapa 5 - simulaciones pareadas (resumen directo)</h2>
<div id="sims"></div>
<p id="error"></p>
</main><script>
const el=id=>document.getElementById(id), n=new Intl.NumberFormat('es-AR');
const pct=x=>x==null?'n/d':(x*100).toFixed(2)+'%';
const num=x=>x==null?'n/d':Number(x).toFixed(4);
const phase={fit:'Ajuste del candidato',simulations:'Simulaciones pareadas',retrospective:'Validacion retrospectiva',paused:'PAUSADO',done:'Completado',retry:'Reconectando runner',blocked:'Bloqueado'};
const put=(id,s)=>el(id).textContent=s;
function duration(s){if(s==null)return 'n/d';const m=Math.floor(s/60);return Math.floor(m/60)+' h '+(m%60)+' min';}
function clock(t){return t?new Date(t*1000).toLocaleString('es-AR'):'n/d';}
function table(headers, rows){return '<table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
async function poll(){
  try{
    const s=await (await fetch('/api/stage5',{cache:'no-store'})).json();
    put('phase',phase[s.phase]||s.phase||'Preparacion');
    put('count',n.format(s.completed)+' de '+n.format(s.target)+' simulaciones - '+n.format(s.percentage)+' %');
    el('bar').value=s.percentage||0;
    put('speed',n.format(s.per_minute||0));
    put('elapsed',duration(s.elapsed_s));
    put('eta',duration(s.eta_s ?? (s.completed===s.target?0:null)));
    put('cpu',n.format(s.cpu_percent||0)+' %');
    put('ram',n.format(s.ram_mib||0)+' MiB');
    put('pids',s.runner_alive?(s.process_ids||[]).join(', '):'Sin runner activo (esperado al finalizar)');
    const watch=s.watchdog_alive?'Activo - PID '+s.watchdog_pid:'Sin latido reciente';
    put('watch',s.restart_paused?watch+' - reinicio pausado':watch);
    put('checkpoint',n.format(s.completed||0)+' confirmadas - '+clock(s.checkpoint_at));
    put('holdout',(s.holdout_count==null?'n/d':s.holdout_count+'/'+(s.comparison?.stage5?.independent?.target||60))+' partidas elegibles');
    put('updated',clock(s.updated_at));
    put('error',s.error||s.holdout_error||'');
    el('report').hidden=!s.report;

    const c=s.comparison||{};
    const active=c.active_model||{};
    const st5=c.stage5||{};
    const gate = st5.retrospective_passed ? '<span class="pill ok">SUPERADA</span>' : '<span class="pill bad">RECHAZADA</span>';
    el('decision').innerHTML =
      '<strong>Modelo activo (servido):</strong> <span class="ok">'+(active.name||'n/d')+'</span><br>'
      +'<span class="muted">SHA-256:</span> <code>'+(active.sha256||'n/d')+'</code><br>'
      +'<span class="muted">Ruta:</span> <code>'+(active.path||'n/d')+'</code><br>'
      +'<span class="muted">Decision etapa 5:</span> NO promover candidato <code>'+(st5.candidate_sha256||'n/d')+'</code>. '
      +'Puerta retrospectiva '+gate+' (ventanas favorables '+(st5.retrospective_positive_windows??'n/d')+'/3). '
      +'Confirmacion independiente: '+(st5.independent?.available??'n/d')+'/'+(st5.independent?.target??60)+' partidas disponibles (insuficiente).<br>'
      +'<span class="muted">Motivo:</span> '+(active.reason||'');

    const rows=(c.rows||[]).map(r=>[
      r.stage,
      r.model,
      r.validation_mean_p==null?'n/d':num(r.validation_mean_p),
      r.validation_top1==null?'n/d':pct(r.validation_top1),
      r.validation_top3==null?'n/d':pct(r.validation_top3),
      r.foldc_mean_p==null?'n/d':num(r.foldc_mean_p),
      r.foldc_top1==null?'n/d':pct(r.foldc_top1),
      n.format(r.simulations||0),
      r.promoted?'<span class="ok">SI</span>':'<span class="bad">NO</span>',
      r.notes||''
    ]);
    el('comparison').innerHTML = table(['Etapa','Modelo','mean_p val','top1 val','top3 val','mean_p fold-C','top1 fold-C','Simulaciones','Promovido','Notas'], rows);

    const m=(s.retrospective||{}).all?.metrics||{};
    const rrows=Object.keys(m).map(k=>{
      const x=m[k]; const d=x.delta; const cls=(k==='log_loss'?(d<=0?'ok':'bad'):(d>=0?'ok':'bad'));
      const ci=x.ci95||[null,null];
      return [k, num(x.base), num(x.candidate), '<span class="'+cls+'">'+(d>=0?'+':'')+num(d)+'</span>', '['+ (ci[0]>=0?'+':'')+num(ci[0])+', '+(ci[1]>=0?'+':'')+num(ci[1])+']'];
    });
    el('retro').innerHTML = rrows.length ? table(['Metrica (pooled, todas las fases)','Estable/control','Candidato','Delta','IC95 pareado'], rrows)
      + '<p class="muted">Fuente: data/nk_martin/style-v7/retrospective.json (195 partidas, 7546 decisiones, bootstrap por partida). Gate: mean_p delta &gt;= +0.005 con IC95 inferior &gt; 0, log_loss no empeora, top1 no cae &gt; 0.01, sin degradacion por fase &gt; 0.01.</p>'
      : '<p class="muted">Sin datos retrospectivos.</p>';

    const dm=(c.stage5||{}).direct_match||{};
    const srows=Object.keys(dm).map(k=>[k, n.format(dm[k].games||0), dm[k].avg_plies??'n/d', (dm[k].score_pct??'n/d')+'%']);
    el('sims').innerHTML = srows.length ? table(['Modelo (match directo candidato vs estable)','Partidas','Plies medios','Puntaje'], srows)
      + '<p class="muted">El match directo mide rendimiento/conducta en juegos pareados; la metrica de fidelidad al estilo es mean_p sobre decisiones humanas (retrospectiva/independiente).</p>'
      : '<p class="muted">Sin resumen de simulaciones.</p>';
  }catch(e){ put('error','Error cargando estado: '+e); }
  finally{ setTimeout(poll, 5000); }
}
poll();
</script></body></html>"""
