"""Vista de la etapa 4. Lee únicamente evidencia persistida de style-v6."""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/nk_martin/style-v6"
OUT5 = ROOT / "data/nk_martin/style-v5"
_records = {}


def read(path, default=None):
    try:
        signature = path.stat().st_mtime_ns
        cached = _records.get(path)
        if cached and cached[0] == signature:
            return cached[1]
        value = json.loads(path.read_bytes())
        _records[path] = (signature, value)
        return value
    except (OSError, ValueError):
        return default


def activity(state, processes, cpu, ram):
    pid = state.get("pid")
    updated = state.get("updated_at")
    root = next((p for p in processes if p["ProcessId"] == pid), None)
    verified = bool(root and "history.stage4" in (root.get("CommandLine") or ""))
    children = {pid} if verified else set()
    if children:
        previous = -1
        while previous != len(children):
            previous = len(children)
            children.update(p["ProcessId"] for p in processes if p["ParentProcessId"] in children)
    readings = children & cpu.keys()
    memory = children & ram.keys()
    return dict(pid=pid, running=verified and bool(updated) and time.time() - updated < 40,
                updated_at=updated, workers=max(0, len(children) - 1),
                cpu_pct_host=round(sum(cpu[p] for p in readings) / (os.cpu_count() or 1), 1) if readings else None,
                ram_mib=round(sum(ram[p] for p in memory), 1) if memory else None)


def simulations():
    file = OUT / "simulations.sqlite3"
    if not file.exists():
        if read(OUT / "state.json", {}).get("phase") != "done":
            return {}
        return read(OUT / "archived-simulation-counts.json", {})
    try:
        with closing(sqlite3.connect(file.as_uri() + "?mode=ro", uri=True, timeout=0.5)) as db:
            return dict(db.execute("SELECT run, count(*) FROM games GROUP BY run"))
    except sqlite3.Error:
        return {}


def status(processes, cpu, ram):
    state = read(OUT / "state.json", {})
    keep_state = read(OUT5 / "keepalive-state.json", {})
    keep_age = time.time() - keep_state.get("updated_at", 0) if keep_state else None
    keepalive = dict(running=bool(keep_state and keep_age is not None and keep_age < 120
                                  and not (OUT5 / "keepalive.stop").exists()),
                     pid=keep_state.get("pid"), updated_at=keep_state.get("updated_at"),
                     stop_requested=(OUT5 / "keepalive.stop").exists())
    exp, exp_secondary = [], []
    for path in OUT.glob("fold-*/*.json"):
        if "." not in path.stem or path.name.endswith(".error.json"):
            continue
        record = read(path)
        if not record or "accepted" not in record or "metrics" not in record:
            continue
        scores = record["metrics"]["all"]
        item = dict(name=f"{record['name']}.w{record.get('top1_w')}", fold=record["fold"],
                    accepted=record["accepted"], top1=scores["top1"], mean_p=scores["mean_p"],
                    completed_at=record.get("completed_at", 0))
        (exp if record.get("top1_w") == 4 else exp_secondary).append(item)
    exp.sort(key=lambda r: r["completed_at"])
    exp_secondary.sort(key=lambda r: r["completed_at"])
    errors = [read(path, {}) for path in OUT.glob("fold-*/*.error.json")
              if not path.with_name(path.name.replace(".error.json", ".json")).exists()]
    sim_counts = simulations()
    runner = activity(state, processes, cpu, ram)
    sim_state = state.get("simulation") or {}
    sim_activity = dict(runner, running=bool(runner["running"] and state.get("phase") == "simulation"),
                        sim_completed=sim_state.get("completed"), sim_target=sim_state.get("target"))
    replay = read(OUT5 / "audit-replay.json", {})
    stage3_eval = read(OUT5 / "evaluation.json", {})
    tests = read(OUT / "playwright-report.json", {}) or read(OUT5 / "playwright-report.json", {})
    done_names = {e["name"] for e in exp if e["fold"] == state.get("fold")}
    protocol = read(OUT / "protocol.json", {})
    primary_names = [e for e in protocol.get("experiments", []) if e.endswith(".w4")]
    nxt = [e[:-3] for e in primary_names if e[:-3] not in {d["name"][:-3] for d in exp if d["fold"] == state.get("fold")}][:6]
    fold_now = state.get("fold") or 1
    return dict(phase=state.get("phase", "preparation"), runner=runner, simulation_runner=sim_activity,
        keepalive=keepalive,
        elapsed_s=max(0, min(time.time(), state.get("updated_at", 0)) - state["started_at"]) if state else None,
        sim_count=sum(sim_counts.values()), sim_counts=sim_counts,
        sims_per_minute=sim_state.get("per_minute") or 0, simulation_target=state.get("games_target", 20000),
        budget_remaining_s=max(0, state["deadline"] - time.time()) if runner["running"] else None,
        experiment_count=len(exp), experiment_total=162,
        secondary_count=len(exp_secondary),
        accepted=sum(r["accepted"] for r in exp), rejected=sum(not r["accepted"] for r in exp),
        experiments=exp, secondary_experiments=exp_secondary,
        current=state.get("active_experiment"), next=nxt,
        best=state.get("best_name"), best_metrics=state.get("best_metrics"),
        stage3_comparison=dict(control=(stage3_eval.get("control") or {})),
        evaluation=read(OUT / "evaluation.json"),
        outer=read(OUT / f"fold-{fold_now}/outer.json"),
        tests=tests, suite=None,
        active_model=replay.get("hashes", {}).get("active"),
        errors=[*errors, *state.get("errors", []),
                *([state["last_error"]] if state.get("last_error") else [])],
        shots=[p.name for p in sorted((OUT / "shots").glob("*.png"), key=lambda p: -p.stat().st_mtime)[:8]])


HTML = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChessOpus · Etapa 4</title>
<style>
:root{color-scheme:dark;--paper:#111613;--card:#1a211d;--line:#303c32;--ink:#f0f4ed;--mute:#b6c5b8;--green:#ace48d;--gold:#f2c878}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
header,main{max-width:1180px;margin:auto;padding:20px}header{display:flex;justify-content:space-between;align-items:center;gap:16px;border-bottom:1px solid var(--line)}
header strong{font-size:1.15rem}nav{display:flex;gap:14px}a{color:var(--green)}h1{margin:0;font-size:clamp(2rem,6vw,3.3rem);letter-spacing:-.045em}h2{font-size:1rem;margin:0 0 12px}
p{margin:.3rem 0 1rem;color:var(--mute)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:12px;margin:18px 0}
article{border:1px solid var(--line);background:var(--card);padding:16px;border-radius:12px;min-width:0}.number{display:block;font-size:1.65rem;font-weight:700;letter-spacing:-.035em}
small,th{color:var(--mute)}.panels{display:grid;grid-template-columns:1.08fr 1fr;gap:12px;margin:12px 0}table{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums}
td,th{padding:7px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}.overflow{overflow:auto;max-height:460px}
code{overflow-wrap:anywhere}.good{color:var(--green)}.warn{color:var(--gold)}canvas{width:100%;height:185px}.shots{display:flex;gap:10px;overflow:auto}.shots img{width:160px;max-height:110px;object-fit:contain;border:1px solid var(--line)}
@media(max-width:760px){.panels{grid-template-columns:1fr}header,main{padding:14px}td,th{padding:6px;font-size:.85rem}}
</style></head><body>
<header><strong>ChessOpus</strong><nav><a href="/stage3">Etapa 3</a><a href="/stage2">Historial · Etapas 1 y 2</a></nav></header>
<main><h1>Etapa 4</h1><p id="activity">Conectando con el orquestador local</p>
<section class="grid" aria-label="Estado">
<article><small>Proceso</small><strong class="number" id="process">—</strong><small id="resources"></small></article>
<article><small>Experimentos primarios (w4)</small><strong class="number" id="experiments">—</strong><small id="decision"></small></article>
<article><small>Simulaciones</small><strong class="number" id="sims">—</strong><small id="simrate"></small></article>
<article><small>Mejor candidato de la ventana</small><strong class="number" id="best">—</strong><small id="timing"></small></article>
</section>
<section class="panels">
<article><h2>Evolución en selección interna (primarios)</h2><canvas id="trend" aria-label="Top-1 y mean p por experimento"></canvas>
<small><span class="good">■ Top-1</span> · <span class="warn">■ mean_p</span></small></article>
<article><h2>Comparación con la etapa 3</h2><div id="stage3cmp"></div><p>Modelo estable (etapa 2)</p><code id="sha"></code></article>
</section>
<section class="panels">
<article><h2>Métricas actuales por fase</h2><div id="phases"></div></article>
<article><h2>Fidelidad por pieza y cambios de piezas</h2><div id="exchanges"></div></article>
</section>
<section class="panels">
<article><h2>Actividad reciente</h2><div class="overflow" id="recent"></div></article>
<article><h2>Próximos experimentos primarios</h2><div id="next"></div><h2>Errores y correcciones</h2><div id="errors"></div></article>
</section>
<article><h2>Pruebas y capturas</h2><p id="tests"></p><div class="shots" id="shots"></div></article>
</main>
<script>
const by=id=>document.getElementById(id);
const text=(id,value)=>{by(id).textContent=value;};
const nf=new Intl.NumberFormat("es-AR",{maximumFractionDigits:1});
const pct=v=>v==null?"—":(v*100).toFixed(2)+" %";
function table(id,head,rows){
  const frame=by(id); frame.replaceChildren();
  if(!rows.length){frame.textContent="Pendiente de evidencia";return}
  const t=document.createElement("table"); const header=t.createTHead().insertRow();
  head.forEach(v=>{const c=document.createElement("th");c.textContent=v;header.append(c)});
  const body=t.createTBody();
  rows.forEach(row=>{const line=body.insertRow();row.forEach(v=>{line.insertCell().textContent=v??"—"})});
  frame.append(t);
}
function chart(items){
  const canvas=by("trend"), dpr=devicePixelRatio||1, w=canvas.clientWidth, h=canvas.clientHeight;
  canvas.width=w*dpr;canvas.height=h*dpr;
  const ctx=canvas.getContext("2d");ctx.scale(dpr,dpr);
  const values=items.flatMap(e=>[e.top1,e.mean_p]);
  if(!values.length){ctx.fillStyle="#b6c5b8";ctx.fillText("Pendiente de resultados",10,18);return}
  const min=Math.floor(Math.min(...values)*20)/20-.01, max=Math.ceil(Math.max(...values)*20)/20+.01;
  const y=v=>h-14-(v-min)/(max-min)*(h-28);
  [min,(min+max)/2,max].forEach(v=>{ctx.fillStyle="#91a692";ctx.fillText(pct(v),2,y(v));ctx.strokeStyle="#303c32";ctx.beginPath();ctx.moveTo(53,y(v));ctx.lineTo(w,y(v));ctx.stroke()});
  for(const [key,color] of [["top1","#ace48d"],["mean_p","#f2c878"]]){
    ctx.strokeStyle=color;ctx.fillStyle=color;ctx.beginPath();
    items.forEach((e,i)=>{const x=58+i*(w-63)/Math.max(items.length-1,1);i?ctx.lineTo(x,y(e[key])):ctx.moveTo(x,y(e[key]));});
    ctx.stroke();
    if(items.length===1){ctx.beginPath();ctx.arc(58,y(items[0][key]),3,0,Math.PI*2);ctx.fill()}
  }
}
const phases={preparation:"Preparación",training:"Entrenamiento",outer_evaluation:"Evaluación externa",simulation:"Simulación",done:"Completado",paused:"Pausado",error:"Error",interrupted:"Interrumpido",simulation_pending:"Simulación pendiente",budget_elapsed:"Presupuesto agotado",experiments_done:"Experimentos completados",partial_smoke:"Smoke parcial"};
async function refresh(){
 try{
  const s=await (await fetch("/api/stage4",{cache:"no-store"})).json(), r=s.runner, sim=s.simulation_runner;
  text("activity",(phases[s.phase]||s.phase)+(s.current?" · "+s.current:""));
  text("process",r.running?"Activo":"Sin proceso activo");
  const res=[r].map(p=>[p.pid?"PID "+p.pid:null,p.cpu_pct_host!=null?"CPU "+nf.format(p.cpu_pct_host)+" %":null,p.ram_mib!=null?nf.format(p.ram_mib)+" MiB":null].filter(Boolean).join(" · "))[0]||"A la espera de telemetría";
  text("resources",res+(s.keepalive?" · Vigilante: "+(s.keepalive.running?"activo PID "+s.keepalive.pid:"ausente")+(s.keepalive.stop_requested?" · parada solicitada":""):""));
  text("experiments",s.experiment_count+" / "+s.experiment_total);
  text("decision",s.accepted+" aceptados · "+s.rejected+" rechazados · +"+s.secondary_count+" secundarios w8");
  text("sims",nf.format(s.sim_count)+" / "+nf.format(s.simulation_target));
  text("simrate",nf.format(s.sims_per_minute||0)+" partidas/min"+(sim.sim_completed!=null?" · "+nf.format(sim.sim_completed)+" en corrida actual":""));
  text("best",s.best||"Pendiente");text("timing",[s.elapsed_s==null?null:nf.format(s.elapsed_s/60)+" min transcurridos",s.budget_remaining_s==null?null:nf.format(s.budget_remaining_s/60)+" min de presupuesto"].filter(Boolean).join(" · "));
  text("sha",s.active_model||"Pendiente de verificación");
  const c3=s.stage3_comparison?.control||{}, ev=s.evaluation||{};
  table("stage3cmp",["Cohorte","Top-1","mean_p","log-loss"],[
    c3.top1!=null?["Etapa 3 · externo (control)",pct(c3.top1),c3.mean_p?.toFixed(4),c3.log_loss?.toFixed(4)]:null,
    ev.candidate?["Etapa 4 · externo retrospectivo",pct(ev.candidate.top1),ev.candidate.mean_p?.toFixed(4),ev.candidate.log_loss?.toFixed(4)]:null
  ].filter(Boolean));
  const metrics=s.outer?.candidate||s.best_metrics||{};
  table("phases",["Fase","Top-1","Top-3","mean_p"],[["opening","Apertura"],["middle","Medio juego"],["ending","Final"]].filter(([k])=>metrics[k]).map(([k,v])=>[v,pct(metrics[k].top1),pct(metrics[k].top3),metrics[k].mean_p?.toFixed(4)]));
  const moves=s.outer?.behavior||{};
  const exchangeRows=[["queen_trade","Dama × dama"],["rook_trade","Torre × torre"],["bishop_for_knight","Alfil × caballo"],["pawn_exchange","Peón × peón"],["capture","Captura"],["check","Jaque"]].filter(([k])=>moves["all."+k]).map(([k,v])=>{const m=moves["all."+k];return[v,pct(m.human),pct(m.model),m.n]});
  if(exchangeRows.length) table("exchanges",["Opción disponible","Humano","Modelo","n"],exchangeRows);
  else table("exchanges",["Pieza","Top-1","mean_p","n"],[["pawn","Peón"],["knight","Caballo"],["bishop","Alfil"],["rook","Torre"],["queen","Dama"],["king","Rey"]].filter(([k])=>metrics["piece_"+k]).map(([k,v])=>[v,pct(metrics["piece_"+k].top1),metrics["piece_"+k].mean_p.toFixed(5),metrics["piece_"+k].n]));
  table("recent",["Ventana","Candidato","Top-1","mean_p","Decisión"],s.experiments.slice(-14).reverse().map(e=>[e.fold,e.name,pct(e.top1),pct(e.mean_p),e.accepted?"Aceptado":"Rechazado"]));
  text("next",s.next.length?s.next.join(" · "):"Pendiente");
  text("errors",s.errors.length?s.errors.slice(-4).map(e=>e.error||String(e)).join(" · "):"Sin errores registrados");
  text("tests",s.tests?.checks?Object.keys(s.tests.checks).length+" comprobaciones · "+(s.tests.errors?.length||0)+" errores de navegador":"Pendiente de ejecución en style-v6 (se conservan las de la etapa 3 si aplica)");
  const shots=by("shots");
  if(shots.dataset.list!==s.shots.join("|")){
    shots.dataset.list=s.shots.join("|");shots.replaceChildren();
    s.shots.forEach(name=>{const a=document.createElement("a");a.href="/stage4/shots/"+encodeURIComponent(name);const img=document.createElement("img");img.alt=name;img.src=a.href;a.append(img);shots.append(a)});
  }
  chart(s.experiments);
 }catch(error){text("activity","Error al leer el estado · "+error);}
}
refresh();setInterval(refresh,5000);
</script></body></html>"""
