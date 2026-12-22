"""Small localhost launcher: GOTV address + which map's model -> runs the live director against the CS2
that is already open (it never starts CS2). CS2 needs -netconport 2121 (set by `autodirector hlae`).

    autodirector gotv            -> http://127.0.0.1:8070
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs" / "live"     # the director writes its own session log there too
LOG = LOG_DIR / "gotv_launcher_console.txt"
ADDR_RE = re.compile(r"^[A-Za-z0-9.\-]+:\d{2,5}$")
ADDR_FIND_RE = re.compile(r"(?<![\w.\-])((?:\d{1,3}\.){3}\d{1,3}|[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+)(?::(\d{2,5}))?")
CAST_RE = re.compile(r"https?://[A-Za-z0-9.\-]+(?::\d{2,5})?(?:/[A-Za-z0-9._~\-/%]*)?")   # no quotes/; possible
PASTE_PW_RE =re.compile(r"(?i)\bpassword\s+(\S+)")
SAFE_RE =re.compile(r"^[^;\"'\r\n\x00]{0,64}$")       # nothing that could chain console commands


def model_dirs() -> dict[str, list[str]]:
    """{models dir: [map names with a .pt]} - installed first, then training output folders."""
    out = {}
    base = ROOT / "models"
    for d in [base / "maps", *sorted(p for p in base.iterdir() if p.is_dir() and p.name not in ("maps",))]:
        maps = sorted(p.stem for p in d.glob("de_*.pt"))
        if maps and (d.name == "maps" or len(maps) >= 3):      # skip old single-map experiment folders
            out[str(d.relative_to(ROOT)).replace("\\", "/")] = maps
    return out


def cs2_up(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


class Runner:
    def __init__(self, netcon_port: int, view_port: int):
        self.proc: subprocess.Popen | None = None
        self.cfg: dict = {}
        self.started = 0.0
        self.netcon_port, self.view_port = netcon_port, view_port
        self.lock = threading.Lock()
        self._cs2 = (0.0, False)

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def cs2(self) -> bool:
        # probe at most every 5 s, and not while the director holds the console
        if self.running():
            return True
        t, ok = self._cs2
        if time.time() - t > 5:
            self._cs2 = (time.time(), cs2_up(self.netcon_port))
        return self._cs2[1]

    def start(self, c: dict) -> str | None:
        raw = str(c.get("gotv", "")).strip()
        pw = (c.get("password") or "").strip()
        # accept pasted console lines like `connect 1.2.3.4:27020; password abc` or a bare ip (default GOTV port)
        m = PASTE_PW_RE.search(raw)
        if m and not pw:
            pw = m.group(1).strip("\"'")
        u = CAST_RE.search(raw)          # `playcast "https://..."` or a bare broadcast url
        if u:
            addr = u.group(0).rstrip("/")
        else:
            m = ADDR_FIND_RE.search(re.sub(r"(?i)\bpassword\b.*", "", raw))
            addr = (m.group(1) + ":" + (m.group(2) or "27020")) if m else ""
        mp, mdir = c.get("map", ""), c.get("models", "models/maps")
        dirs = model_dirs()
        if not (u or ADDR_RE.match(addr)):
            return f"couldn't find a server address in {raw[:60]!r} - expected 1.2.3.4:27020 or playcast \"https://...\""
        if not SAFE_RE.match(pw):
            return "password can't contain ; or quotes"
        if mdir not in dirs or (mp and mp not in dirs[mdir]):
            return f"no {mp} model in {mdir}"
        with self.lock:
            if self.running():
                return "already running - stop it first"
            if not cs2_up(self.netcon_port):
                return f"CS2 isn't reachable on netcon port {self.netcon_port} - open CS2 first (autodirector hlae)"
            cmd = [sys.executable, "-m", "autodirector.cli", "live", "--models", mdir,
                   *(["--force-map", mp] if mp else []), "--connect", addr, "--no-open", "--device", c.get("device", "cpu"),
                   "--netcon-port", str(self.netcon_port), "--view-port", str(self.view_port)]
            if pw:
                cmd += ["--password", pw]
            if c.get("dry_run"):
                cmd.append("--dry-run")
            if c.get("no_replays"):
                cmd.append("--no-replays")
            env = os.environ | {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log = open(LOG, "w", encoding="utf-8")
            log.write(f"$ {' '.join(cmd if not pw else [x if x != pw else '***' for x in cmd])}\n")
            log.flush()
            self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env,
                                         creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            self.cfg = {"gotv": addr, "map": mp or "auto (server's map)", "models": mdir, "dry_run": bool(c.get("dry_run")),
                        "device": c.get("device", "cpu")}
            self.started = time.time()
        return None

    def stop(self, leave_server: bool) -> None:
        with self.lock:
            if self.running():
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
                self.proc.wait(timeout=10)
            self.proc = None
        if leave_server:
            try:
                with socket.create_connection(("127.0.0.1", self.netcon_port), timeout=1) as s:
                    s.sendall(b"disconnect\n")
            except OSError:
                pass

    def state(self) -> dict:
        lines = []
        if LOG.exists():
            try:
                lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
            except OSError:
                pass
        run = self.running()
        return {"running": run, "exit": None if run or self.proc is None else self.proc.returncode,
                "cfg": self.cfg if run else {}, "uptime": time.time() - self.started if run else 0,
                "cs2": self.cs2(), "models": model_dirs(), "log": lines,
                "view": f"http://127.0.0.1:{self.view_port}", "netcon_port": self.netcon_port}


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>GOTV Director</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#16181d;--ink2:#5b6270;--line:#e2e5ea;--acc:#2563eb;--ok:#15803d;--bad:#b91c1c;--mono:#0f172a;--monobg:#f1f3f6}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#171a21;--ink:#e8eaee;--ink2:#9aa3b2;--line:#272c36;--acc:#60a5fa;--ok:#4ade80;--bad:#f87171;--mono:#d6dbe4;--monobg:#0b0d11}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px}h1{font-size:20px;margin:0 0 4px}.sub{color:var(--ink2);margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:640px){.grid{grid-template-columns:1fr}}
label{display:block;font-size:13px;color:var(--ink2);margin-bottom:4px}
input,select{width:100%;padding:9px 10px;border:1px solid var(--line);border-radius:7px;background:var(--bg);color:var(--ink);font:inherit}
.row{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin-top:12px}.row label{display:flex;gap:6px;align-items:center;margin:0;color:var(--ink)}
.row input[type=checkbox]{width:auto}
button{padding:9px 16px;border-radius:7px;border:1px solid var(--line);background:var(--card);color:var(--ink);font:inherit;cursor:pointer}
button.go{background:var(--acc);border-color:var(--acc);color:#fff}button:disabled{opacity:.5;cursor:default}
.status{display:flex;gap:18px;flex-wrap:wrap;font-size:14px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;vertical-align:middle}
.err{color:var(--bad);margin-top:10px;min-height:1em}a{color:var(--acc)}
pre{background:var(--monobg);color:var(--mono);border-radius:7px;padding:12px;height:320px;overflow:auto;font:12px/1.45 ui-monospace,Consolas,monospace;margin:0;white-space:pre-wrap;word-break:break-word}
</style></head><body><main>
<h1>GOTV Director</h1><p class="sub">Connects the CS2 that's already open to a GOTV server and directs it with the model you pick. It never starts CS2.</p>
<div class="card"><div class="status" id="status"></div></div>
<div class="card">
 <div class="grid">
  <div><label for="gotv">GOTV server / CSTV url</label><input id="gotv" placeholder="1.2.3.4:27020  or  playcast &quot;https://cstv.../b&quot;" autocomplete="off"></div>
  <div><label for="pw">Password (optional)</label><input id="pw" type="password" autocomplete="off"></div>
  <div><label for="map">Map model</label><select id="map"></select></div>
  <div><label for="dir">Model set</label><select id="dir"></select></div>
 </div>
 <div class="row">
  <label><input type="checkbox" id="dry"> Dry run (score only, don't move the camera)</label>
  <label><input type="checkbox" id="norep"> No instant replays</label>
  <label>Device <select id="dev" style="width:auto"><option>cpu</option><option>cuda</option></select></label>
 </div>
 <div class="row"><button class="go" id="start">Connect &amp; direct</button><button id="stop">Stop</button>
  <label><input type="checkbox" id="leave" checked> Leave the server on stop</label></div>
 <div class="err" id="err"></div>
</div>
<div class="card"><label>Director log</label><pre id="log"></pre></div>
</main><script>
const $=id=>document.getElementById(id);let models={},filled=false;
function fillDirs(){const d=$("dir"),cur=d.value;d.innerHTML="";for(const k of Object.keys(models)){const o=document.createElement("option");o.value=k;o.textContent=k==="models/maps"?"installed (models/maps)":k;d.appendChild(o)}if(cur&&models[cur])d.value=cur;fillMaps()}
function fillMaps(){const m=$("map"),cur=m.value;m.innerHTML='<option value="">auto (map from server)</option>';for(const k of models[$("dir").value]||[]){const o=document.createElement("option");o.value=k;o.textContent=k.replace("de_","");m.appendChild(o)}if(cur)m.value=cur}
$("dir").onchange=fillMaps;
try{const s=JSON.parse(localStorage.getItem("gotvui")||"{}");if(s.gotv)$("gotv").value=s.gotv}catch(e){}
async function poll(){let s;try{s=await (await fetch("/api/state")).json()}catch(e){$("status").textContent="launcher not reachable";return}
 if(!filled||JSON.stringify(models)!==JSON.stringify(s.models)){models=s.models;fillDirs();filled=true}
 const dot=(ok,txt)=>`<span><span class="dot" style="background:var(${ok?"--ok":"--bad"})"></span>${txt}</span>`;
 let h=dot(s.cs2,s.cs2?`CS2 reachable (netcon :${s.netcon_port})`:`CS2 not reachable on :${s.netcon_port} — open it with <code>autodirector hlae</code>`);
 if(s.running){h+=dot(true,`directing ${s.cfg.gotv} with <b>${s.cfg.map}</b> (${s.cfg.models})${s.cfg.dry_run?" · dry run":""} · ${Math.round(s.uptime)}s`)+`<span><a href="${s.view}" target="_blank">live view ↗</a></span>`}
 else h+=dot(false,s.exit!=null?`stopped (exit ${s.exit})`:"idle");
 $("status").innerHTML=h;$("start").disabled=s.running||!s.cs2;$("stop").disabled=!s.running;
 const L=$("log"),bottom=L.scrollTop+L.clientHeight>=L.scrollHeight-8;L.textContent=s.log.join("\n");if(bottom)L.scrollTop=L.scrollHeight}
$("start").onclick=async()=>{$("err").textContent="";try{localStorage.setItem("gotvui",JSON.stringify({gotv:$("gotv").value}))}catch(e){}
 const r=await (await fetch("/api/start",{method:"POST",body:JSON.stringify({gotv:$("gotv").value,password:$("pw").value,map:$("map").value,models:$("dir").value,dry_run:$("dry").checked,no_replays:$("norep").checked,device:$("dev").value})})).json();
 if(r.error)$("err").textContent=r.error;poll()};
$("stop").onclick=async()=>{await fetch("/api/stop",{method:"POST",body:JSON.stringify({leave:$("leave").checked})});poll()};
poll();setInterval(poll,1500);
</script></body></html>"""


def serve(port: int = 8070, netcon_port: int = 2121, view_port: int = 8060, open_browser: bool = True):
    run = Runner(netcon_port, view_port)

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/api/state":
                self._send(200, json.dumps(run.state()))
            elif self.path in ("/", "/index.html"):
                self._send(200, PAGE, "text/html; charset=utf-8")
            else:
                self._send(404, "{}")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                body = {}
            if self.path == "/api/start":
                self._send(200, json.dumps({"error": run.start(body)}))
            elif self.path == "/api/stop":
                run.stop(bool(body.get("leave", True)))
                self._send(200, "{}")
            else:
                self._send(404, "{}")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    url = f"http://127.0.0.1:{port}"
    print(f"GOTV director launcher: {url}  (CS2 netcon :{netcon_port}, live view :{view_port})", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    finally:
        run.stop(leave_server=False)
