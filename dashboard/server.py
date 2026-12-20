"""Dashboard de monitoreo de la etapa 2 de ChessOpus (solo lectura).

Sirve en http://127.0.0.1:5001. Lee en vivo state.json, experiments.jsonl,
sim/games.jsonl y los procesos python (CPU/RAM via CIM). No escribe nada en
el proyecto ni interfiere con el orquestador. Ejecutar:

    python -m dashboard.server [--port 5001]
"""

import argparse
import json
import re
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import stage3
from . import stage4 as stage4dash
from . import stage5 as stage5dash

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "data" / "nk_martin" / "style-v4"
V3 = ROOT / "data" / "nk_martin" / "style-v3"
STATE = V4 / "state.json"
EXPLOG = V4 / "experiments.jsonl"
GAMES = V4 / "sim" / "games.jsonl"
MINI = V4 / "sim" / "mini.jsonl"
ERR_ANALYSIS = V4 / "error-analysis.json"
QUALITY_V3 = V3 / "quality-final.json"
SHOT_DIRS = [V4 / "shots", V3 / "shots"]
V3_TOP1 = 0.5298165137614679
V3_MEAN_P = 0.4485432746433022
EXP_TOTAL = 26

_cache = {"processes": [], "cpu": {}, "ram": {}, "ts": 0.0}
_samples = deque(maxlen=600)  # (ts, sim_count)
_lock = threading.Lock()


def _cim():
    script = (
        "$p = Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name LIKE 'stockfish%'\" "
        "| Select-Object ProcessId,ParentProcessId,CommandLine,WorkingSetSize "
        "| ConvertTo-Json -Compress; "
        "$c = Get-CimInstance Win32_PerfFormattedData_PerfProc_Process "
        "| Where-Object { $_.Name -like 'python*' -or $_.Name -like 'stockfish*' } "
        "| Select-Object IDProcess,PercentProcessorTime,WorkingSetPrivate "
        "| ConvertTo-Json -Compress; "
        "Write-Output $p; Write-Output '---'; Write-Output $c"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=20,
        ).stdout
        left, _, right = out.partition("---")
        procs = json.loads(left) if left.strip() else []
        perf = json.loads(right) if right.strip() else []
        if isinstance(procs, dict):
            procs = [procs]
        if isinstance(perf, dict):
            perf = [perf]
        cpu = {int(p["IDProcess"]): p.get("PercentProcessorTime", 0) for p in perf}
        ram = {int(p["IDProcess"]): (p.get("WorkingSetPrivate") or 0) / 1048576
               for p in perf}
        return procs, cpu, ram
    except Exception:
        return [], {}, {}


def _refresh():
    procs, cpu, ram = _cim()
    with _lock:
        _cache.update(processes=procs, cpu=cpu, ram=ram, ts=time.time())


def _poller():
    while True:
        _refresh()
        time.sleep(3)


def _orchestrator_info():
    with _lock:
        procs = list(_cache["processes"])
        cpu = dict(_cache["cpu"])
        ram = dict(_cache["ram"])
        ts = _cache["ts"]
    mains = [
        p for p in procs
        if "history.orchestrator" in (p.get("CommandLine") or "")
        and "--budget-hours" in (p.get("CommandLine") or "")
        and "spawn_main" not in (p.get("CommandLine") or "")
    ]
    # el proceso real es el mas profundo de la cadena lanzador -> orquestador
    ids_main = {p["ProcessId"] for p in mains}
    parent_of = {p["ProcessId"]: p.get("ParentProcessId") for p in mains}

    def depth(pid):
        n, seen = 0, set()
        while parent_of.get(pid) in ids_main and pid not in seen:
            seen.add(pid)
            pid = parent_of[pid]
            n += 1
        return n

    main = max(mains, key=lambda p: depth(p["ProcessId"])) if mains else None
    pids = set()
    if main:
        pids.add(int(main["ProcessId"]))
        changed = True
        while changed:
            changed = False
            for p in procs:
                if p.get("ParentProcessId") in pids and int(p["ProcessId"]) not in pids:
                    pids.add(int(p["ProcessId"]))
                    changed = True
    total_cpu = sum(cpu.get(pid, 0) for pid in pids)
    total_ram = sum(ram.get(pid, 0) for pid in pids)
    cmd = (main or {}).get("CommandLine") or ""
    budget_h = 7.0
    m = re.search(r"--budget-hours\s+([\d.]+)", cmd)
    if m:
        budget_h = float(m.group(1))
    sim_total = 10000
    m = re.search(r"--sim-total\s+(\d+)", cmd)
    if m:
        sim_total = int(m.group(1))
    return dict(
        running=main is not None,
        pid=int(main["ProcessId"]) if main else None,
        worker_pids=sorted(pids),
        n_processes=len(pids),
        cpu_percent=round(total_cpu, 1),
        ram_mb=round(total_ram, 1),
        budget_h=budget_h,
        sim_total=sim_total,
        metrics_age_s=round(time.time() - ts, 1) if ts else None,
    )


def _count_lines(path, archived_count=0):
    if not path.exists():
        return archived_count
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return sum(1 for line in fh if line.strip())


def _read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _experiments():
    rows = []
    if EXPLOG.exists():
        for line in EXPLOG.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def status():
    state = _read_json(STATE, {})
    info = _orchestrator_info()
    phase = state.get("phase", "desconocida")
    started = state.get("started_at")
    # si el proceso murio, el presupuesto guardado en el arranque sigue siendo el real
    if not info["running"]:
        # reutilizar el ultimo presupuesto conocido desde el estado si existe
        info["budget_h"] = state.get("budget_hours", info["budget_h"])
        info["sim_total"] = state.get("sim_total", info["sim_total"])
    now = time.time()
    elapsed = (now - started) if started else 0
    budget_s = info["budget_h"] * 3600
    remaining = max(0.0, budget_s - elapsed)
    exps = _experiments()
    accepted = [e for e in exps if e.get("accepted")]
    best_name = state.get("best_name")
    if best_name and best_name != "v3" and not any(
            e.get("name") == best_name and e.get("accepted") for e in accepted):
        accepted = accepted + [dict(name=best_name)]  # aceptado cuyo registro quedo como error (bug ya corregido)
    errors = [e for e in exps if e.get("error")]
    closed = phase == "done"
    sims = _count_lines(GAMES, state.get("sims_done", 0) if closed else 0)
    mini = _count_lines(MINI, state.get("mini_sims", 0) if closed else 0)
    _samples.append((now, sims))
    # velocidad: partidas/min en la ventana de ~60 s (o desde el arranque del server)
    rate = None
    if len(_samples) >= 2:
        t0, c0 = _samples[0]
        for ts, c in _samples:
            if now - ts <= 65:
                t0, c0 = ts, c
                break
        dt = now - t0
        if dt >= 5:
            rate = round((sims - c0) / dt * 60, 2)
    if phase == "done":
        label = "finalizado"
    elif info["running"]:
        label = "ejecutando"
    elif errors or state.get("errors"):
        label = "detenido con errores"
    else:
        label = "detenido"
    best = state.get("best_metrics") or {}
    # persistir presupuesto/sim_total en estado para lecturas futuras (solo en memoria del server)
    history = [
        dict(name=e.get("name"), mean_p=e.get("mean_p"), top1=e.get("top1"),
             accepted=bool(e.get("accepted")), error=e.get("error"))
        for e in exps if e.get("mean_p") is not None or e.get("error")
    ]
    shots = []
    for d in SHOT_DIRS:
        if d.exists():
            for f in sorted(d.glob("*.png")):
                shots.append(dict(name=f.name, dir=d.name,
                                  url=f"/shots/{f.name}", mtime=f.stat().st_mtime))
    shots.sort(key=lambda s: -s["mtime"])
    exp_done = len(state.get("done") or [e.get("name") for e in exps])
    exp_total = max(EXP_TOTAL, exp_done)
    sims_frac = sims / info["sim_total"] if info["sim_total"] else 0
    exp_frac = exp_done / exp_total
    overall = round(0.15 * exp_frac + 0.85 * sims_frac, 4) if phase != "experiments" \
        else round(0.15 * exp_frac, 4)
    return dict(
        label=label, phase=phase, pid=info["pid"], n_processes=info["n_processes"],
        worker_pids=info["worker_pids"], cpu_percent=info["cpu_percent"],
        ram_mb=info["ram_mb"], started_at=started, elapsed_s=elapsed,
        budget_s=budget_s, remaining_s=remaining,
        exp_done=exp_done, exp_total=exp_total,
        exp_accepted=len(accepted), exp_rejected=len(exps) - len(accepted) - len(errors),
        exp_errors=len(errors), experiments=history[-30:],
        best_name=state.get("best_name"), best=best,
        v3=dict(mean_p=V3_MEAN_P, top1=V3_TOP1),
        sims=sims, mini_sims=mini, sim_total=info["sim_total"],
        sims_per_min=rate, overall_progress=overall,
        fidelity={
            k: best[k] for k in best
            if k.startswith("unseen_") or k in ("all", "book", "unseen", "choice")
        },
        error_analysis=_read_json(ERR_ANALYSIS, {}),
        quality_v3=_read_json(QUALITY_V3, {}),
        state_errors=state.get("errors", []),
        shots=shots[:8],
        updated_at=now,
    )


HTML = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<title>ChessOpus · Monitor de entrenamiento</title>
<style>
:root{--bg:#0b0f17;--card:#141b29;--card2:#1a2334;--txt:#e6edf7;--mut:#8ea0b8;--acc:#4cc2ff;--ok:#3ddc84;--warn:#ffb454;--bad:#ff6b6b;--line:#24314a}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(1200px 600px at 70% -10%,#16233a,var(--bg));color:var(--txt);font:14px/1.45 "Segoe UI",system-ui,sans-serif;padding:18px}
h1{font-size:20px;margin:0 0 2px} .sub{color:var(--mut);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:14px}
.card{background:linear-gradient(180deg,var(--card2),var(--card));border:1px solid var(--line);border-radius:14px;padding:14px 16px;box-shadow:0 8px 24px #0006}
.card h2{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--mut);margin:0 0 10px}
.big{font-size:26px;font-weight:700}.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}.acc{color:var(--acc)}
.bar{height:10px;background:#0d1420;border:1px solid var(--line);border-radius:6px;overflow:hidden;margin:8px 0 4px}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,#2ea6ff,#3ddc84);transition:width .6s}
.row{display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px dashed #ffffff10}
.row:last-child{border:0}.k{color:var(--mut)} .v{font-weight:600;text-align:right}
table{width:100%;border-collapse:collapse;font-size:12px}td,th{padding:4px 6px;border-bottom:1px solid #ffffff10;text-align:left}
.pill{display:inline-block;padding:2px 10px;border-radius:20px;font-weight:700;font-size:12px}
.pill.run{background:#0f3d26;color:var(--ok)} .pill.stop{background:#3d2f0f;color:var(--warn)} .pill.done{background:#10344d;color:var(--acc)} .pill.err{background:#3d1414;color:var(--bad)}
img.shot{width:100%;border-radius:10px;border:1px solid var(--line)}
.shots{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
.mono{font-family:Consolas,monospace;font-size:12px;color:var(--mut)}
canvas{width:100%;height:150px}
</style></head><body>
<h1>ChessOpus · Monitor de entrenamiento <span id="pill" class="pill run">…</span></h1>
<div class="sub">Datos reales de <span class="mono">state.json</span>, bitácora y procesos del sistema · actualización cada 5 s · <span id="upd"></span></div>
<div class="grid" id="cards"></div>
<div class="grid">
 <div class="card" style="grid-column:span 2"><h2>Coincidencia con tus jugadas — validación reservada (mean_p y top1)</h2><canvas id="chart" width="700" height="150"></canvas><div id="chartlegend" class="mono"></div></div>
 <div class="card"><h2>Fidelidad por fase (modelo actual)</h2><div id="phases"></div></div>
</div>
<div class="grid">
 <div class="card" style="grid-column:span 2"><h2>Últimos experimentos</h2><div id="exps"></div></div>
 <div class="card"><h2>Errores y correcciones recientes</h2><div id="errs"></div></div>
</div>
<div class="grid">
 <div class="card"><h2>Dónde falla más (análisis de errores)</h2><div id="erranalysis"></div></div>
 <div class="card"><h2>Calidad v3 — humano vs modelo (referencia)</h2><div id="quality"></div></div>
 <div class="card" style="grid-column:span 2"><h2>Últimas capturas (Playwright headless)</h2><div class="shots" id="shots"></div></div>
</div>
<script>
const $=id=>document.getElementById(id);
const pct=(x,d=2)=>x==null?"—":(100*x).toFixed(d)+"%";
const fmtT=s=>{s=Math.max(0,Math.floor(s));const h=Math.floor(s/3600),m=Math.floor(s%3600/60),ss=s%60;return h+"h "+String(m).padStart(2,"0")+"m "+String(ss).padStart(2,"0")+"s"};
const bar=(f,label)=>`<div class="bar"><i style="width:${(100*Math.min(1,f||0)).toFixed(1)}%"></i></div><div class="mono">${label||""}</div>`;
function rows(o){return Object.entries(o).map(([k,v])=>`<div class="row"><span class="k">${k}</span><span class="v">${v}</span></div>`).join("")}
function drawChart(hist){
 const c=$("chart"),x=c.getContext("2d"),W=c.width,H=c.height;
 x.clearRect(0,0,W,H); x.strokeStyle="#24314a"; x.fillStyle="#8ea0b8"; x.font="11px sans-serif";
 const vals=hist.filter(h=>h.mean_p!=null).map(h=>h.mean_p);
 if(vals.length<2){x.fillText("todavía sin serie suficiente",10,20);return}
 let lo=Math.min(...vals,0.4428)*0.995, hi=Math.max(...vals,0.4485)*1.002;
 const X=i=>30+i*(W-45)/Math.max(1,vals.length-1), Y=v=>H-22-(v-lo)/(hi-lo)*(H-36);
 x.strokeStyle="#ffb454"; x.setLineDash([5,4]); x.beginPath();
 x.moveTo(X(0),Y(0.4485432746433022)); x.lineTo(X(vals.length-1),Y(0.4485432746433022)); x.stroke(); x.setLineDash([]);
 x.fillText("v3 = 0,4485",X(0),Y(0.4485432746433022)-5);
 x.strokeStyle="#3ddc84"; x.lineWidth=2; x.beginPath();
 vals.forEach((v,i)=> i?x.lineTo(X(i),Y(v)):x.moveTo(X(i),Y(v))); x.stroke();
 x.lineWidth=1;
 hist.filter(h=>h.mean_p!=null).forEach((h,i)=>{ if(h.accepted){x.fillStyle="#3ddc84"; x.beginPath(); x.arc(X(i),Y(h.mean_p),4,0,7); x.fill();} });
 $("chartlegend").textContent="mean_p por experimento (verde = aceptado) · rango "+lo.toFixed(4)+"–"+hi.toFixed(4);
}
async function tick(){
 try{
  const s=await (await fetch("/api/status")).json();
  $("upd").textContent="actualizado "+new Date(s.updated_at*1000).toLocaleTimeString();
  const pill=$("pill");
  pill.textContent=s.label.toUpperCase();
  pill.className="pill "+(s.label=="ejecutando"?"run":s.label=="finalizado"?"done":s.label.includes("error")?"err":"stop");
  const best=s.best||{}, ball=best.all||{};
  const dtTop1 = ball.top1!=null ? (ball.top1-s.v3.top1)*100 : null;
  const inicio = s.started_at? new Date(s.started_at*1000).toLocaleString():"—";
  $("cards").innerHTML=`
   <div class="card"><h2>Proceso</h2><div class="big ${s.label=="ejecutando"?"ok":s.label=="finalizado"?"acc":"bad"}">${s.label}</div>
     ${rows({"PID":s.pid??"—","Procesos (main+workers)":s.n_processes,"Inicio":inicio,"Transcurrido":fmtT(s.elapsed_s),"Restante est.":fmtT(s.remaining_s),"Presupuesto":fmtT(s.budget_s)})}</div>
   <div class="card"><h2>Progreso general</h2><div class="big">${(100*s.overall_progress).toFixed(1)}%</div>
     ${bar(s.overall_progress,"15% experimentos + 85% simulaciones")}
     ${rows({"Experimentos":s.exp_done+" / "+s.exp_total,"Aceptados":s.exp_accepted,"Rechazados":s.exp_rejected,"Con error":s.exp_errors,"Fase interna":s.phase})}</div>
   <div class="card"><h2>Simulación</h2><div class="big">${s.sims.toLocaleString()} <span class="acc" style="font-size:16px">/ ${s.sim_total.toLocaleString()}</span></div>
     ${bar(s.sims/s.sim_total,"mini-simulaciones: "+s.mini_sims)}
     ${rows({"Velocidad":s.phase=="experiments"?"fase de experimentos":s.sims_per_min==null?"calculando…":s.sims_per_min+" partidas/min","ETA simulación":(s.sims_per_min>0?fmtT((s.sim_total-s.sims)/s.sims_per_min*60):"—")})}</div>
   <div class="card"><h2>Recursos (orquestador)</h2><div class="big">${s.cpu_percent}% <span class="acc" style="font-size:16px">CPU</span></div>
     ${rows({"RAM total":s.ram_mb.toFixed(0)+" MB","CPU":s.cpu_percent+" %","PIDs":(s.worker_pids||[]).join(", ")||"—"})}</div>
   <div class="card"><h2>Coincidencia con tus jugadas</h2><div class="big">${pct(ball.top1)}</div><div class="mono">top-1 exacto · modelo: ${s.best_name||"—"}</div>
     ${rows({"v3 (referencia)":pct(s.v3.top1),"Diferencia":dtTop1==null?"—":(dtTop1>=0?"+":"")+dtTop1.toFixed(2)+" pp","mean_p actual":ball.mean_p?.toFixed(4)??"—","mean_p v3":s.v3.mean_p.toFixed(4)})}</div>`;
  const ph=best;
  const line=(label,g)=> g?`<div class="row"><span class="k">${label} (n=${g.n})</span><span class="v">top1 ${pct(g.top1,1)} · mean_p ${g.mean_p.toFixed(3)}</span></div>`:"";
  $("phases").innerHTML=line("Apertura inédita",ph.unseen_opening)+line("Medio juego inédito",ph.unseen_middle)+line("Final inédito",ph.unseen_ending)+line("Repertorio",ph.book)+line("Inéditas total",ph.unseen)+line("Todo",ph.all);
  drawChart(s.experiments||[]);
  $("exps").innerHTML=`<table><tr><th>Experimento</th><th>mean_p</th><th>top1</th><th>Estado</th></tr>`+
    [...(s.experiments||[])].reverse().slice(0,10).map(e=>`<tr><td>${e.name}</td><td>${e.mean_p?.toFixed(4)??"—"}</td><td>${pct(e.top1,1)}</td><td>${e.error?'<span class="bad">error</span>':e.accepted?'<span class="ok">aceptado</span>':'<span class="warn">rechazado</span>'}</td></tr>`).join("")+`</table>`;
  const seenErr=new Set();
  const errRows=[...(s.state_errors||[]),...(s.experiments||[]).filter(e=>e.error)]
    .filter(e=>{const k=e.name+"|"+e.error; if(seenErr.has(k))return false; seenErr.add(k); return true;})
    .map(e=>`<div class="row"><span class="k">${e.name}</span><span class="v bad">${String(e.error).slice(0,90)}</span></div>`);
  $("errs").innerHTML=errRows.slice(-6).join("")||'<div class="mono">Sin errores registrados.</div>';
  const ea=s.error_analysis||{};
  $("erranalysis").innerHTML=Object.entries(ea).slice(0,10).map(([k,v])=>`<div class="row"><span class="k">${k}</span><span class="v">${(100*v.rate).toFixed(1)}% errado (n=${v.n})</span></div>`).join("")||'<div class="mono">Se genera tras cada mejora aceptada.</div>';
  const q=(s.quality_v3||{}).validation||{};
  const qa=q.all||{};
  $("quality").innerHTML=qa.n?rows({"Pérdida media humano":Math.round(qa.human_mean_cp)+" cp","Pérdida media modelo":Math.round(qa.model_expected_cp)+" cp","Errores ≥200cp humano":pct(qa.human_ge200,1),"Errores ≥200cp modelo":pct(qa.model_ge200,1),"Partidas analizadas":qa.n}):'<div class="mono">Sin datos.</div>';
  $("shots").innerHTML=(s.shots||[]).map(sh=>`<figure style="margin:0"><img class="shot" src="${sh.url}" alt="${sh.name}"><figcaption class="mono">${sh.name} · ${sh.dir}</figcaption></figure>`).join("")||'<div class="mono">Todavía no hay capturas de esta etapa (se generan con Playwright al cerrar cada ciclo mayor).</div>';
 }catch(e){ $("upd").textContent="sin conexión con el servidor: "+e; }
}
tick(); setInterval(tick,5000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/stage5", "/api/stage5", "/stage5/report") or (
                path == "/" and (stage5dash.OUT / "state.json").is_file()):
            if path == "/api/stage5":
                with _lock:
                    process_info = (_cache["processes"], _cache["cpu"], _cache["ram"])
                body = json.dumps(stage5dash.status(*process_info)).encode("utf-8")
                kind = "application/json"
            elif path == "/stage5/report":
                file = stage5dash.OUT / "informe-etapa5.md"
                if not file.is_file():
                    self.send_error(404)
                    return
                body = file.read_bytes()
                kind = "text/plain; charset=utf-8"
            else:
                body = stage5dash.HTML.encode("utf-8")
                kind = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif path in ("/", "/stage3", "/stage2"):
            document = HTML if path == "/stage2" else stage3.HTML
            body = document.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/stage4":
            body = stage4dash.HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/stage4":
            with _lock:
                processes, cpu, ram = _cache["processes"], _cache["cpu"], _cache["ram"]
            body = json.dumps(stage4dash.status(processes, cpu, ram)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif path.startswith("/stage4/shots/"):
            name = Path(unquote(path.rsplit("/", 1)[-1])).name
            file = stage4dash.OUT / "shots" / name
            if not file.is_file() or file.suffix.lower() != ".png":
                self.send_error(404)
                return
            body = file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/stage3":
            with _lock:
                processes, cpu, ram = _cache["processes"], _cache["cpu"], _cache["ram"]
            body = json.dumps(stage3.status(processes, cpu, ram)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif path.startswith("/stage3/shots/"):
            name = Path(unquote(path.rsplit("/", 1)[-1])).name
            file = stage3.OUT / "shots" / name
            if not file.is_file() or file.suffix.lower() != ".png":
                self.send_error(404)
                return
            body = file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/api/status"):
            body = json.dumps(status()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/shots/"):
            name = Path(self.path[len("/shots/"):]).name
            for d in SHOT_DIRS:
                f = d / name
                if f.exists():
                    data = f.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_error(404)
        else:
            self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5001)
    args = parser.parse_args()
    threading.Thread(target=_poller, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Dashboard ChessOpus en http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
