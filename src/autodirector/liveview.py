"""Localhost view of the live director: status, per-player model values, and a console that
interleaves CS2's console output with the director's own decisions. Read-only."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SPAM = ("CSVCMsg_UserCommands", "TrueView found no newly executed command",
        "from atlas (",   # renderer: shadow atlas full for a frame (wide free-cam views); harmless
        )


def is_spam(line: str) -> bool:
    return not line.strip() or any(s in line for s in SPAM)


class LiveView:
    def __init__(self, port: int = 8060):
        self.port = port
        self.state: dict = {"status": {"msg": "starting"}, "players": []}
        self.events: deque = deque(maxlen=400)
        self.seq = 0
        self.lock = threading.Lock()

    def log(self, src: str, text: str):
        with self.lock:
            self.seq += 1
            self.events.append({"id": self.seq, "t": time.time(), "src": src, "text": text})

    def set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def snapshot(self, after: int) -> dict:
        with self.lock:
            return {"state": self.state, "events": [e for e in self.events if e["id"] > after], "seq": self.seq}

    def start(self):
        view = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/state"):
                    after = int(self.path.split("after=")[-1]) if "after=" in self.path else 0
                    body, ctype = json.dumps(view.snapshot(after)).encode(), "application/json"
                else:
                    body, ctype = PAGE.encode(), "text/html; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", self.port), H)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return self


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Director Live</title>
<style>
:root{--surface:#fcfcfb;--page:#f4f3ef;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;
 --ct:#2a78d6;--t:#eb6834;--bar:#2a78d6;--ale:#1baf7a;--epi:#eda100;--cam:#0b0b0b;--dir:#6250d6;--warn:#c4302b}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--surface:#1a1a19;--page:#111110;--ink:#f0efec;--ink2:#c3c2b7;
 --muted:#898781;--grid:#2c2c2a;--axis:#383835;--ct:#3987e5;--t:#d95926;--bar:#3987e5;--ale:#199e70;--epi:#c98500;--cam:#f0efec;--dir:#9085e9;--warn:#e66767}}
:root[data-theme="dark"]{--surface:#1a1a19;--page:#111110;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;
 --ct:#3987e5;--t:#d95926;--bar:#3987e5;--ale:#199e70;--epi:#c98500;--cam:#f0efec;--dir:#9085e9;--warn:#e66767}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:13px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1280px;margin:0 auto;padding:16px}
h1{font-size:18px;margin:0 0 2px;font-weight:600}.sub{color:var(--ink2);font-size:12px;margin-bottom:12px}
.tiles{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:12px}
.tile{background:var(--surface);border:1px solid var(--grid);border-radius:10px;padding:8px 12px;flex:1;min-width:130px}
.tile .k{color:var(--ink2);font-size:11px}.tile .v{font-size:18px;font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.card{background:var(--surface);border:1px solid var(--grid);border-radius:10px;padding:10px 12px;margin-bottom:12px}
.card h2{font-size:13px;margin:0 0 6px;font-weight:600}.card p{margin:0 0 8px;color:var(--ink2);font-size:11px}
.wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--ink2);font-weight:500;font-size:11px}th:nth-child(-n+3),td:nth-child(-n+3){text-align:left}
tr.dead td{color:var(--muted)}tr.oncam td{font-weight:600}
.team{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:6px;vertical-align:middle}
.cam{display:inline-block;font-size:10px;border:1px solid var(--cam);border-radius:999px;padding:0 6px;margin-left:6px}
.meter{display:inline-flex;align-items:center;gap:6px;justify-content:flex-end}
.meter i{display:inline-block;height:8px;border-radius:0 4px 4px 0;background:var(--bar);min-width:1px}
.meter.ale i{background:var(--ale)}.meter.epi i{background:var(--epi)}
.meter span{min-width:42px;display:inline-block}
.console{height:340px;overflow:auto;font:12px/1.5 ui-monospace,Consolas,monospace;background:var(--page);border-radius:8px;padding:8px}
.console div{white-space:pre-wrap;word-break:break-word}
.console .director{color:var(--dir)}.console .warn{color:var(--warn)}.console .ts{color:var(--muted);margin-right:8px}
.bar{display:flex;gap:8px;align-items:center;margin-bottom:6px;flex-wrap:wrap}
.chip{border:1px solid var(--axis);background:var(--surface);color:var(--ink2);border-radius:999px;padding:2px 10px;cursor:pointer;font:inherit;font-size:12px}
.chip[aria-pressed="true"]{border-color:var(--ink);color:var(--ink);font-weight:600}
.legend{display:flex;gap:14px;color:var(--ink2);font-size:11px;flex-wrap:wrap;margin-bottom:6px}
.legend b{display:inline-block;width:10px;height:8px;border-radius:2px;margin-right:4px;vertical-align:middle}
</style></head><body><main>
<h1>Director live</h1><div class="sub" id="sub">connecting…</div>
<div class="tiles" id="tiles"></div>
<div class="card"><h2>Players</h2>
<p>Score = the model's value for putting the camera on this player now (what it ranks on). Kill/death % = predicted chance within 2 s.
Uncertainty (σ, reward units): aleatoric = randomness of the situation, epistemic = model doubt.</p>
<div class="legend"><span><b style="background:var(--ct)"></b>CT</span><span><b style="background:var(--t)"></b>T</span>
<span><b style="background:var(--bar)"></b>score</span><span><b style="background:var(--ale)"></b>aleatoric σ</span><span><b style="background:var(--epi)"></b>epistemic σ</span></div>
<div class="wrap"><table id="players"></table></div></div>
<div class="card"><h2>Console</h2>
<div class="bar" role="group" aria-label="Console filter"><button class="chip" data-f="all" aria-pressed="true">All</button>
<button class="chip" data-f="director" aria-pressed="false">Director only</button><button class="chip" data-f="cs2" aria-pressed="false">CS2 only</button>
<label style="color:var(--ink2);font-size:12px"><input type="checkbox" id="follow" checked> follow</label></div>
<div class="console" id="console" aria-live="polite"></div></div>
</main>
<script>
let after=0,filter="all",EV=[];
const fmt=(v,d=2)=>v==null?"–":(v>=0?"+":"")+v.toFixed(d), pc=v=>v==null?"–":(v*100).toFixed(0)+"%";
function meter(v,max,cls,txt){const w=Math.max(1,Math.min(1,Math.abs(v)/max)*70);return `<span class="meter ${cls||""}"><i style="width:${w}px"></i><span>${txt}</span></span>`}
document.querySelectorAll(".chip").forEach(b=>b.onclick=()=>{filter=b.dataset.f;document.querySelectorAll(".chip").forEach(x=>x.setAttribute("aria-pressed",x===b));drawConsole()});
function drawConsole(){const c=document.getElementById("console");
 c.innerHTML=EV.filter(e=>filter==="all"||e.src===filter).slice(-300).map(e=>{const t=new Date(e.t*1000).toLocaleTimeString();
  const cls=e.src==="director"?(e.text.startsWith("!")?"director warn":"director"):"";
  return `<div class="${cls}"><span class="ts">${t}</span>${e.src==="director"?"[director] ":"[cs2] "}${e.text.replace(/</g,"&lt;")}</div>`}).join("");
 if(document.getElementById("follow").checked)c.scrollTop=c.scrollHeight}
function render(s){const st=s.status||{},P=s.players||[];
 document.getElementById("sub").textContent=`${st.map||"?"} · ${st.model||"no model"} · inference ${st.device||"?"} ${st.infer_ms!=null?st.infer_ms.toFixed(1)+" ms":""} · GSI ${st.gsi_hz!=null?st.gsi_hz.toFixed(0)+" Hz":"–"}${st.dry_run?" · DRY RUN (camera not controlled)":""}`;
 const tiles=[["Phase",st.phase||"–"],["Round",st.round??"–"],["Camera on",st.cam||"–"],["Held",st.held!=null?st.held.toFixed(1)+" s":"–"],
  ["Switch margin",st.margin!=null?st.margin.toFixed(3):"–"],["Last cut",st.last_cut||"–"],["Status",st.msg||"–"]];
 document.getElementById("tiles").innerHTML=tiles.map(([k,v])=>`<div class="tile"><div class="k">${k}</div><div class="v" title="${v}">${v}</div></div>`).join("");
 const mx=Math.max(0.05,...P.map(p=>Math.abs(p.score||0))),umx=Math.max(0.02,...P.map(p=>Math.max(p.q_ale||0,p.q_epi||0)));
 let h="<tr><th>#</th><th>Player</th><th>Weapon</th><th>HP</th><th>K/D</th><th>Team $</th><th>Score</th><th>Kill ≤2s</th><th>Death ≤2s</th><th>Kill ≤8s</th><th>Death ≤8s</th><th>Aleatoric σ</th><th>Epistemic σ</th><th>Nearest enemy</th></tr>";
 P.forEach(p=>{h+=`<tr class="${p.alive?"":"dead"} ${p.on_cam?"oncam":""}"><td>${p.rank??"–"}</td>
  <td><span class="team" style="background:var(${p.team==="CT"?"--ct":"--t"})"></span>${p.name}${p.on_cam?'<span class="cam">CAM</span>':""}${p.target&&!p.on_cam?'<span class="cam">→ next</span>':""}</td>
  <td>${p.weapon||"–"}</td><td>${p.alive?p.hp:"dead"}</td><td>${p.kills}/${p.deaths}</td><td>${p.team_money!=null?"$"+Math.round(p.team_money/1000)+"k / "+Math.round(p.team_equip/1000)+"k":"–"}</td>
  <td>${p.alive?meter(p.score,mx,"",fmt(p.score)):"–"}</td>
  <td>${p.alive?pc(p.k2):"–"}</td><td>${p.alive?pc(p.d2):"–"}</td><td>${p.alive?pc(p.k8):"–"}</td><td>${p.alive?pc(p.d8):"–"}</td>
  <td>${p.alive&&p.q_ale!=null?meter(p.q_ale,umx,"ale",p.q_ale.toFixed(3)):"–"}</td>
  <td>${p.alive&&p.q_epi!=null?meter(p.q_epi,umx,"epi",p.q_epi.toFixed(3)):"–"}</td>
  <td>${p.alive&&p.enemy_dist!=null?Math.round(p.enemy_dist)+" u":"–"}</td></tr>`});
 document.getElementById("players").innerHTML=h}
async function tick(){try{const r=await fetch("/state?after="+after,{cache:"no-store"});const d=await r.json();
 if(d.events.length){EV=EV.concat(d.events).slice(-1000);after=d.seq;drawConsole()}render(d.state)}
 catch(e){document.getElementById("sub").textContent="director not running (start autodirector play / live)"}}
tick();setInterval(tick,400);
</script></body></html>"""
