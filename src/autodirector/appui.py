"""One-click app: pick a demo -> Launch -> CS2 opens under HLAE, the demo plays, the AI director cuts the camera,
and the director's live view shows up in the same page.

    autodirector app            -> http://127.0.0.1:8080
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import launcher

ROOT = launcher.ROOT
LOG_DIR = ROOT / "logs" / "live"
LOG = LOG_DIR / "app_console.txt"
STEPS = [("demo", "Prepare demo"), ("mapdata", "Map data"), ("checks","Check Steam & anti-cheat"), ("hlae", "HLAE"),
         ("gsi", "Game state config"), ("cs2", "Start CS2"), ("director", "Start director")]


class App:
    def __init__(self, netcon_port: int, view_port: int):
        self.netcon_port, self.view_port = netcon_port, view_port
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.worker: threading.Thread | None = None
        self.cancel = threading.Event()
        self.steps: dict[str, dict] = {}
        self.info: dict = {}
        self.error: str | None = None
        self.msgs: list[str] = []
        self._pre = (0.0, {})

    # ------------------------------------------------------------ helpers
    def say(self, msg: str):
        self.msgs = (self.msgs + [time.strftime("%H:%M:%S ") + msg])[-60:]

    def step(self, key: str, status: str, detail: str = ""):
        self.steps[key] = {"status": status, "detail": detail}
        if detail:
            self.say(f"[{key}] {detail}")

    def director_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def busy(self) -> bool:
        return (self.worker is not None and self.worker.is_alive()) or self.director_running()

    def preflight(self) -> dict:
        t, d = self._pre
        if time.time() - t > 4:
            hlae = launcher.find_hlae()
            d = {"steam": launcher.steam_running(), "cs2_found": launcher.find_csgo_dir() is not None,
                 "cs2_running": launcher.cs2_running(), "netcon": launcher.netcon_up(self.netcon_port),
                 "anticheat": launcher.anticheat_running(), "hlae": hlae.name if hlae else None,
                 "maps": launcher.installed_maps()}
            self._pre = (time.time(), d)
        return d

    # ------------------------------------------------------------ launch pipeline
    def start(self, c: dict) -> str | None:
        src = Path(str(c.get("path", "")).strip().strip('"'))
        if not src.is_file():
            return "pick a demo file first"
        if not launcher.is_demo(src):
            return "that isn't a demo (.dem, .dem.zst, .dem.gz or .dem.bz2)"
        with self.lock:
            if self.busy():
                return "already running - press Stop first"
            self.cancel.clear()
            self.steps = {k: {"status": "todo", "detail": ""} for k, _ in STEPS}
            self.error, self.info, self.msgs = None, {"demo": src.name}, []
            self.worker = threading.Thread(target=self._pipeline, args=(src, c), daemon=True)
            self.worker.start()
        return None

    def _pipeline(self, src: Path, c: dict):
        cur = "demo"
        try:
            self.step("demo", "run", f"reading {src.name}")
            dem = launcher.prepare_demo(src, log=self.say)
            mp = launcher.demo_map(dem)
            maps = launcher.installed_maps()
            if mp not in maps:
                raise RuntimeError(f"this demo is on {mp or 'an unknown map'}; there are models for "
                                   f"{', '.join(m.replace('de_', '') for m in maps)} only")
            self.info["map"] = mp
            self.step("demo", "ok", f"{mp} - {dem.name}")

            cur = "mapdata"
            if launcher.map_data_ready(mp):
                self.step("mapdata", "ok", "map geometry installed")
            else:
                self.step("mapdata", "run", "downloading map geometry (~150 MB, one time)")
                launcher.ensure_map_data(mp, log=self.say)
                self.step("mapdata", "ok", "map geometry installed")

            cur = "checks"
            self.step("checks", "run")
            reuse = launcher.netcon_up(self.netcon_port)
            if not reuse:
                if launcher.cs2_running():
                    if not c.get("close_cs2"):
                        raise RuntimeError("CS2 is already open in normal mode - close it (or tick "
                                           "\"close CS2 if it's open\") so it can be restarted with the director")
                    self.say("closing the open CS2")
                    launcher.close_cs2()
                    time.sleep(3)
                ac = launcher.anticheat_running()
                if ac:
                    raise RuntimeError(f"anti-cheat is running: {', '.join(ac)}. Quit it completely (tray icon -> "
                                       "exit; for Vanguard also stop the vgc service or reboot without it) and retry")
                if not launcher.steam_running():
                    raise RuntimeError("Steam isn't running - start Steam and log in, then press Launch again")
            self.step("checks", "ok", "reusing the CS2 that's already open in director mode" if reuse else
                      "Steam running, no anti-cheat")

            cur = "hlae"
            if reuse:
                self.step("hlae", "skip", "CS2 already open")
            else:
                self.step("hlae", "run")
                hlae = launcher.find_hlae()
                newer = launcher.hlae_outdated(hlae)
                if hlae is None or newer:
                    self.step("hlae", "run", f"downloading HLAE {newer or ''} from github.com/advancedfx")
                    hlae = launcher.install_hlae(log=self.say)
                self.step("hlae", "ok", hlae.name)

            cur = "gsi"
            from .cs2 import install_gsi
            path, changed = install_gsi(3000)
            if changed and reuse:
                raise RuntimeError("installed the game state config - CS2 has to restart once to load it: "
                                   "close CS2 and press Launch again")
            self.step("gsi", "ok", "installed" if changed else "up to date")

            cur = "cs2"
            if reuse:
                self.step("cs2", "skip", "already open")
            else:
                self.step("cs2", "run", "starting CS2 through HLAE (first start can take a minute or two)")
                launcher.launch_cs2(hlae, self.netcon_port)
                if not launcher.wait_netcon(self.netcon_port, 300, alive=lambda: not self.cancel.is_set()):
                    if self.cancel.is_set():
                        raise RuntimeError("stopped")
                    raise RuntimeError("CS2 didn't open its console port within 5 minutes. If HLAE showed an "
                                       "error dialog, CS2 probably updated: wait for a new HLAE release")
                self.step("cs2", "ok", "CS2 is up")
            if self.cancel.is_set():
                raise RuntimeError("stopped")

            cur = "director"
            self.step("director", "run", "loading the model and the demo")
            cmd = [sys.executable, "-m", "autodirector.cli", "play", str(dem), "--no-open",
                   "--netcon-port", str(self.netcon_port), "--view-port", str(self.view_port),
                   "--device", c.get("device") or "cpu"]
            if not c.get("replays"):
                cmd.append("--no-replays")
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log = open(LOG, "w", encoding="utf-8")
            log.write("$ " + " ".join(cmd) + "\n")
            log.flush()
            env = os.environ | {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            with self.lock:
                self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env,
                                             creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            end = time.time() + 60
            while time.time() < end and self.director_running() and not launcher.netcon_up(self.view_port):
                time.sleep(0.5)
            if not self.director_running():
                raise RuntimeError(f"the director exited (code {self.proc.returncode}) - see the log below")
            self.step("director", "ok", "directing - the demo is loading in CS2")
        except Exception as e:                                  # noqa: BLE001 - shown in the UI
            self.error = str(e) or type(e).__name__
            self.step(cur, "err", self.error)

    def stop(self, close_cs2: bool):
        self.cancel.set()
        with self.lock:
            if self.director_running():
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True,
                               creationflags=launcher.NO_WINDOW)
                self.proc.wait(timeout=10)
        if close_cs2:
            launcher.close_cs2()
        elif launcher.netcon_up(self.netcon_port):
            import socket
            try:
                with socket.create_connection(("127.0.0.1", self.netcon_port), timeout=1) as s:
                    s.sendall(b"disconnect\n")
            except OSError:
                pass
        self.say("stopped")

    def state(self) -> dict:
        lines = []
        if LOG.exists() and self.proc is not None:
            try:
                lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
            except OSError:
                pass
        run = self.director_running()
        return {"busy": self.busy(), "running": run, "steps": self.steps, "labels": STEPS, "info": self.info,
                "error": self.error, "msgs": self.msgs, "log": lines, "pre": self.preflight(),
                "live": run and launcher.netcon_up(self.view_port),
                "exit": None if run or self.proc is None else self.proc.returncode,
                "view": f"http://127.0.0.1:{self.view_port}"}


def browse() -> str:
    """Native Windows file dialog (the server runs on the user's machine, so it can show one)."""
    out = {}

    def run():
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        out["p"] = filedialog.askopenfilename(
            parent=root, title="Pick a CS2 demo", initialdir=str(Path.home() / "Downloads"),
            filetypes=[("CS2 demos", "*.dem *.zst *.gz *.bz2"), ("All files", "*.*")])
        root.destroy()

    t = threading.Thread(target=run)
    t.start()
    t.join()
    return str(Path(out["p"])) if out.get("p") else ""


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CS2 Auto Director</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#16181d;--ink2:#5b6270;--line:#e2e5ea;--acc:#2563eb;--ok:#15803d;--bad:#b91c1c;--warn:#b45309;--mono:#0f172a;--monobg:#f1f3f6;--hover:#eef2f8}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#171a21;--ink:#e8eaee;--ink2:#9aa3b2;--line:#272c36;--acc:#60a5fa;--ok:#4ade80;--bad:#f87171;--warn:#fbbf24;--mono:#d6dbe4;--monobg:#0b0d11;--hover:#1e232c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px}h1{font-size:22px;margin:0 0 4px}.sub{color:var(--ink2);margin:0 0 18px}
h2{font-size:15px;margin:0 0 10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;margin-bottom:16px}
.pre{display:flex;gap:18px;flex-wrap:wrap;font-size:14px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;vertical-align:middle}
.pick{display:flex;gap:8px}.pick input{flex:1;min-width:0}
input,select{padding:9px 10px;border:1px solid var(--line);border-radius:7px;background:var(--bg);color:var(--ink);font:inherit}
button{padding:9px 16px;border-radius:7px;border:1px solid var(--line);background:var(--card);color:var(--ink);font:inherit;cursor:pointer;white-space:nowrap}
button.go{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600;padding:11px 26px}button:disabled{opacity:.5;cursor:default}
.recent{margin-top:10px;max-height:210px;overflow:auto;border:1px solid var(--line);border-radius:7px}
.recent div{display:flex;justify-content:space-between;gap:12px;padding:7px 10px;cursor:pointer;font-size:14px;border-bottom:1px solid var(--line)}
.recent div:last-child{border-bottom:0}.recent div:hover,.recent div.sel{background:var(--hover)}.recent span{color:var(--ink2);white-space:nowrap}
.recent b{font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.row{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin-top:14px}.row label{display:flex;gap:6px;align-items:center}
.steps{list-style:none;margin:0;padding:0}.steps li{display:flex;gap:10px;padding:5px 0;font-size:14px}.steps .ic{width:18px;text-align:center}
.steps .d{color:var(--ink2)}.err{color:var(--bad);margin-top:10px;font-weight:500}
.warn{color:var(--warn)}a{color:var(--acc)}
iframe{width:100%;height:78vh;border:1px solid var(--line);border-radius:10px;background:var(--card)}
pre{background:var(--monobg);color:var(--mono);border-radius:7px;padding:12px;max-height:260px;overflow:auto;font:12px/1.45 ui-monospace,Consolas,monospace;margin:0;white-space:pre-wrap;word-break:break-word}
details summary{cursor:pointer;color:var(--ink2);font-size:14px}
</style></head><body><main>
<h1>CS2 Auto Director</h1><p class="sub">Pick a demo, press Launch. CS2 opens with HLAE, the demo plays, and the AI picks the camera. The director view appears below.</p>
<div class="card"><div class="pre" id="pre">checking…</div></div>
<div class="card" id="setup">
 <h2>1. Demo</h2>
 <div class="pick"><input id="path" placeholder="C:\Users\you\Downloads\match.dem  (.dem, .dem.zst, .dem.gz)"><button id="browse">Browse…</button></div>
 <div class="recent" id="recent"></div>
 <div class="row">
  <label><input type="checkbox" id="closecs"> Close CS2 if it's open in normal mode</label>
  <label><input type="checkbox" id="replays"> Save instant replays (needs ffmpeg)</label>
 </div>
 <div class="row"><button class="go" id="go">Launch</button><button id="stop">Stop</button>
  <label><input type="checkbox" id="stopcs"> also close CS2</label></div>
 <div class="err" id="err"></div>
</div>
<div class="card" id="progress" hidden><h2>2. Launch</h2><ul class="steps" id="steps"></ul></div>
<div id="viewwrap" hidden>
 <div class="row" style="margin:0 0 8px"><h2 style="margin:0">3. Director view</h2><a id="viewlink" target="_blank">open in its own tab ↗</a></div>
 <iframe id="view" title="director live view"></iframe>
</div>
<div class="card" style="margin-top:16px"><details><summary>Director log</summary><pre id="log"></pre></details></div>
</main><script>
const $=id=>document.getElementById(id);let viewSet=false;
const fmt=b=>b>1e9?(b/1e9).toFixed(1)+" GB":(b/1e6).toFixed(0)+" MB";
const ago=t=>{const s=Date.now()/1000-t;return s<3600?Math.round(s/60)+" min ago":s<86400?Math.round(s/3600)+" h ago":Math.round(s/86400)+" d ago"};
try{const p=localStorage.getItem("ad_path");if(p)$("path").value=p}catch(e){}
async function recent(){const r=await (await fetch("/api/recent")).json();const el=$("recent");el.innerHTML="";
 if(!r.length){el.innerHTML='<div><span>no demos found in Downloads / Desktop / Documents — use Browse…</span></div>';return}
 for(const d of r){const row=document.createElement("div");row.title=d.path;row.innerHTML=`<b></b><span>${fmt(d.size)} · ${ago(d.mtime)}</span>`;
  row.querySelector("b").textContent=d.name;row.onclick=()=>{$("path").value=d.path;mark()};el.appendChild(row)}mark()}
function mark(){for(const r of $("recent").children)r.classList.toggle("sel",r.title===$("path").value)}
$("path").oninput=mark;
$("browse").onclick=async()=>{$("browse").disabled=true;try{const r=await (await fetch("/api/browse",{method:"POST"})).json();if(r.path){$("path").value=r.path;mark()}}finally{$("browse").disabled=false}};
$("go").onclick=async()=>{$("err").textContent="";viewSet=false;try{localStorage.setItem("ad_path",$("path").value)}catch(e){}
 const r=await (await fetch("/api/start",{method:"POST",body:JSON.stringify({path:$("path").value,close_cs2:$("closecs").checked,replays:$("replays").checked})})).json();
 if(r.error)$("err").textContent=r.error;poll()};
$("stop").onclick=async()=>{await fetch("/api/stop",{method:"POST",body:JSON.stringify({close_cs2:$("stopcs").checked})});poll()};
const icon={todo:"○",run:"◐",ok:"✓",skip:"–",err:"✕"},col={ok:"--ok",err:"--bad",run:"--acc",skip:"--ink2",todo:"--ink2"};
async function poll(){let s;try{s=await (await fetch("/api/state")).json()}catch(e){$("pre").textContent="app not reachable — is the launcher window still open?";return}
 const p=s.pre,dot=(ok,t,w)=>`<span><span class="dot" style="background:var(${ok?"--ok":w?"--warn":"--bad"})"></span>${t}</span>`;
 $("pre").innerHTML=dot(p.steam,p.steam?"Steam running":"Steam not running")+dot(p.cs2_found,p.cs2_found?"CS2 installed":"CS2 not found")
  +dot(!p.anticheat.length,p.anticheat.length?"Anti-cheat running: "+p.anticheat.join(", ")+" — quit it first":"No anti-cheat running")
  +dot(!!p.hlae,p.hlae?"HLAE "+p.hlae.replace("hlae_","").replaceAll("_","."):"HLAE will be downloaded on first launch",true)
  +dot(p.netcon||!p.cs2_running,p.netcon?"CS2 open in director mode":p.cs2_running?"CS2 open in normal mode (will need a restart)":"CS2 closed",true)
  +dot(true,"Maps: "+p.maps.map(m=>m.replace("de_","")).join(", "));
 const any=Object.keys(s.steps).length>0;$("progress").hidden=!any;
 if(any)$("steps").innerHTML=s.labels.map(([k,l])=>{const st=s.steps[k]||{status:"todo"};return `<li><span class="ic" style="color:var(${col[st.status]})">${icon[st.status]}</span><span>${l}</span><span class="d"></span></li>`}).join("");
 if(any)[...$("steps").children].forEach((li,i)=>{const st=s.steps[s.labels[i][0]];li.querySelector(".d").textContent=st&&st.detail?"— "+st.detail:""});
 if(s.error)$("err").textContent=s.error;
 $("go").disabled=s.busy;$("stop").disabled=!s.busy;
 $("viewwrap").hidden=!s.live;$("viewlink").href=s.view;
 if(s.live&&!viewSet){$("view").src=s.view;viewSet=true} if(!s.running)viewSet=false;
 const L=$("log"),bottom=L.scrollTop+L.clientHeight>=L.scrollHeight-8;L.textContent=[...s.msgs,"",...s.log].join("\n");if(bottom)L.scrollTop=L.scrollHeight}
recent();poll();setInterval(poll,1500);
</script></body></html>"""


def serve(port: int = 8080, netcon_port: int = 2121, view_port: int = 8060, open_browser: bool = True):
    app = App(netcon_port, view_port)

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def _local(self) -> bool:
            # only this machine's browser may drive CS2 (blocks other sites POSTing to localhost)
            host = (self.headers.get("Host") or "").split(":")[0]
            origin = self.headers.get("Origin")
            return host in ("127.0.0.1", "localhost") and (origin is None or origin in (
                f"http://127.0.0.1:{port}", f"http://localhost:{port}"))

        def do_GET(self):
            if not self._local():
                return self._send(403, "{}")
            if self.path == "/api/state":
                self._send(200, json.dumps(app.state()))
            elif self.path == "/api/recent":
                self._send(200, json.dumps(launcher.recent_demos()))
            elif self.path in ("/", "/index.html"):
                self._send(200, PAGE, "text/html; charset=utf-8")
            else:
                self._send(404, "{}")

        def do_POST(self):
            if not self._local():
                return self._send(403, "{}")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                body = {}
            if self.path == "/api/start":
                self._send(200, json.dumps({"error": app.start(body)}))
            elif self.path == "/api/stop":
                app.stop(bool(body.get("close_cs2")))
                self._send(200, "{}")
            elif self.path == "/api/browse":
                self._send(200, json.dumps({"path": browse()}))
            else:
                self._send(404, "{}")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    url = f"http://127.0.0.1:{port}"
    print(f"CS2 Auto Director: {url}   (keep this window open; close it to quit)", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop(close_cs2=False)
