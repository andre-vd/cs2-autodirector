"""Live director: GSI -> model -> policy -> netcon camera commands.

Works identically for a live match you are spectating (GOTV / in-server
spectator) and for a demo playing back inside CS2.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .constants import R, WEAPONS
from .cs2 import Netcon, find_csgo_dir, install_gsi
from .gsi import GameClock, GSIServer, LiveFrame, LiveState
from .mapsplit import MapModels
from .model import mc_uncertainty
from .policy import Director, DirectorConfig
from .shots import CHASE, NADE, POV, WIDE, Shot, ShotPlanner, load_angles

# Tried in order until one demonstrably moves the camera (verified via GSI).
SPEC_TEMPLATES = [
    'spec_player "{name}"',
    "spec_player_by_accountid {accountid}",
    "slot{key}",
]


def _accountid(steamid: str) -> int:
    try:
        return int(steamid) - 76561197960265728
    except ValueError:
        return 0


class CameraSwitcher:
    def __init__(self, netcon: Netcon, templates: list[str], log=print):
        self.netcon = netcon
        self.templates = templates
        self.ti = 0
        self.locked = len(templates) == 1
        self.pending: tuple[str, float] | None = None
        self.fails = 0
        self.last_sent: tuple[str, float] = ("", 0.0)
        self.log = log

    def command(self, frame: LiveFrame, key: str) -> str:
        i = frame.keys.index(key)
        slot = frame.slots[i]
        return self.templates[self.ti].format(
            name=frame.names[i].replace('"', ""), accountid=_accountid(key), steamid=key,
            key=(slot if slot > 0 else 10) if slot >= 0 else i + 1)

    def observe(self, frame: LiveFrame, now: float):
        if self.pending is None:
            return
        key, t = self.pending
        if frame.spectating == key:
            if not self.locked:
                self.log(f"[camera] '{self.templates[self.ti]}' works - locked in")
            self.locked, self.pending, self.fails = True, None, 0
        elif now - t > 1.5:
            self.pending = None
            self.fails += 1
            if not self.locked and self.fails >= 2 and self.ti + 1 < len(self.templates):
                self.ti += 1
                self.fails = 0
                self.log(f"[camera] switching command style -> '{self.templates[self.ti]}'")

    def switch(self, frame: LiveFrame, key: str, now: float):
        if self.last_sent[0] == key and now - self.last_sent[1] < 0.6:
            return
        cmd = self.command(frame, key)
        self.netcon.send(cmd)
        self.last_sent = (key, now)
        self.pending = (key, now)


class ShotCamera:
    """Applies planner shots to CS2.
      pov / chase: spec_mode (2 / 3) then spec_player - in that order, because spec_player is
                   ignored while the free camera is active
      wide:        free camera launched from a nearby player's view, flown to a verified spot
                   (freecam.PullOut)
      nade:        free camera launched from the thrower, chasing the grenade (freecam.GrenadeChase),
                   on CS2's live grenade position when GSI sends it, else on our predicted arc
    modes = (first person, chase, free cam) spec_mode values."""

    def __init__(self, netcon: Netcon, switcher: CameraSwitcher, modes=(2, 3, 4), log=print,
                 map_name: str | None = None):
        from .freecam import FreeCam
        self.netcon, self.switcher, self.modes, self.log = netcon, switcher, modes, log
        self.fc = FreeCam(netcon, modes[2])
        self.kind: str | None = None
        self.script = None
        self.shot_id = None
        self.map_name = map_name
        self.grenades: dict = {}          # latest GSI "grenades" block (updated by the live loop)
        self.positions: dict = {}         # key -> live feet position of alive players
        self.hlae = False                 # HLAE camera override (ad_cam) available
        self.names: dict = {}             # key -> player name (for ad_cam track)
        self.sides: dict = {}             # key -> "CT" / "T"
        self.track_sent = (None, 0.0)
        self.hl_state = None              # (kind, t0, data) of the active HLAE shot
        self.chase_pov_sid = None         # chase shot that fell back to first person (wall behind the player)

    def load_hlae(self, script_path: str, wait: float = 6.0) -> bool:
        n = self.netcon.mark()
        self.netcon.send(f'mirv_script_load "{script_path}"')
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:
            if any("autodirector_cam loaded" in ln for ln in self.netcon.since(n)):
                self.hlae = True
                break
            time.sleep(0.05)
        return self.hlae

    def _hl_cut(self, pos, look):
        from .nades import aim_angles
        p, y = aim_angles(np.asarray(pos, float), np.asarray(look, float))
        self.netcon.send(f"ad_cam cut {pos[0]:.1f} {pos[1]:.1f} {pos[2]:.1f} {p:.2f} {y:.2f} 90")

    def _hl_visible_names(self, spot, side: str | None = None):
        """Names of alive players with a clear line from the spot (within 2600u), optionally one side only."""
        from .mapstate import visibility
        vc = visibility(self.map_name or "")
        if vc is None:
            return []
        c = np.asarray(spot, float)
        out = []
        for k, v in self.positions.items():
            p = v + [0, 0, 40.0]
            if side and self.sides.get(k) != side:
                continue
            if np.linalg.norm(p - c) < 2600 and vc.is_visible(tuple(c), tuple(p)) and k in self.names:
                out.append(self.names[k])
        return out

    def _hl_wide_focus(self, spot):
        """Centroid of alive players with a clear line from the spot (live)."""
        from .mapstate import visibility
        vc = visibility(self.map_name or "")
        pts = [v + [0, 0, 40.0] for v in self.positions.values()]
        if vc is None or not pts:
            return None
        c = np.asarray(spot, float)
        pts = np.array(pts)
        near = pts[np.linalg.norm(pts - c, axis=1) < 2600]
        if not len(near):
            return None
        vis = np.asarray(vc.is_visible_many(np.repeat(c[None], len(near), 0), near))
        return near[vis].mean(0) if vis.any() else None

    def _hlae_apply(self, shot: Shot, now: float) -> bool:
        """Drive ad_cam for wide / nade shots. Returns True if handled."""
        sid = (shot.kind, shot.player, json.dumps(shot.angle, sort_keys=True, default=str) if shot.angle else None,
               id(shot.nade) if shot.nade else None)
        new = self.shot_id != sid
        if shot.kind == WIDE and shot.angle and "spot" in shot.angle:
            spot = shot.angle["spot"]
            if new:
                if shot.angle.get("side") and self.kind not in (NADE, WIDE):
                    # buy-time spawn cinematic: let go of the spectated player (free cam) so nothing in the
                    # shot or HUD is tied to them; the next POV / chase shot re-selects a player
                    self.netcon.send(f"spec_mode {self.modes[2] if len(self.modes) > 2 else 4}")
                fov = float(spot.get("fov", 90))
                if "yaw" in spot and "pitch" in spot:          # designed shot: its own framing and lens
                    x, y, z = spot["pos"]
                    self.netcon.send(f"ad_cam cut {x:.1f} {y:.1f} {z:.1f} {spot['pitch']:.2f} {spot['yaw']:.2f} {fov:.0f}")
                else:
                    self._hl_cut(spot["pos"], shot.angle["focus"])
                mv = spot.get("move")
                if spot.get("type") in ("establishing", "topdown") and mv:
                    # one motion: a slow dolly with the aim locked on the zone -> parallax, no pan-hunting
                    tgt = spot.get("target") or shot.angle["focus"]
                    self.netcon.send(f"ad_cam lockon {tgt[0]:.1f} {tgt[1]:.1f} {tgt[2]:.1f}")
                    to = mv["to"]
                    self.netcon.send(f"ad_cam move {to[0]:.1f} {to[1]:.1f} {to[2]:.1f} 7.0")
                else:
                    # one motion: a static camera operator - holds while the players stay in frame, eases a pan
                    # when they drift out (dead zone 9 deg, <= 35 deg/s); subjects fixed at the cut
                    names = sorted(self._hl_visible_names(spot["pos"], shot.angle.get("side")))
                    if names:
                        self.netcon.send("ad_cam operator " + ",".join(n.replace(" ", "") for n in names) + " 9 35")
                    else:
                        tgt = spot.get("target") or shot.angle["focus"]
                        self.netcon.send(f"ad_cam lockon {tgt[0]:.1f} {tgt[1]:.1f} {tgt[2]:.1f}")
                self.shot_id, self.kind = sid, WIDE
            return True
        if shot.kind == NADE and shot.nade and shot.nade.get("ride"):
            nd = shot.nade
            if new:
                e = nd["eye"]
                # hard cut to the thrower's eyes looking along the throw, then ride the projectile
                self.netcon.send(f"ad_cam cut {e[0]:.1f} {e[1]:.1f} {e[2]:.1f} {nd['pitch0']:.2f} {nd['yaw0']:.2f} 95")
                tt, path = np.asarray(nd["t"]), np.asarray(nd["path"])
                step = max(1, len(tt) // 24)
                self.netcon.send("ad_cam ridepath " + " ".join(
                    f"{tt[i]:.2f} {path[i][0]:.1f} {path[i][1]:.1f} {path[i][2]:.1f}" for i in range(0, len(tt), step)))
                self.netcon.send(f"ad_cam ride {path[0][0]:.1f} {path[0][1]:.1f} {path[0][2]:.1f}")
                self.shot_id, self.kind = sid, NADE
            return True
        if shot.kind == NADE and shot.nade and shot.nade.get("cam") is not None:
            nd = shot.nade
            tt, path = np.asarray(nd["t"]), np.asarray(nd["path"])
            if new:
                self._hl_cut(nd["cam"], path[0])
                self.netcon.send("ad_cam lookrate 9")
                self.netcon.send("ad_cam autofov 0")
                if nd.get("dolly"):
                    self.netcon.send("ad_cam path " + " ".join(f"{t:.2f} {x:.1f} {y:.1f} {z:.1f}" for t, x, y, z in nd["dolly"]))
                # the script finds the real projectile near the release point and frames it every frame
                self.netcon.send(f"ad_cam nade {path[0][0]:.1f} {path[0][1]:.1f} {path[0][2]:.1f}")
                self.hl_state = now
                self.shot_id, self.kind = sid, NADE
            q = min(now - self.hl_state + 0.05, tt[-1])
            g = self._grenade_pos(shot.player, now)
            if g is None:
                g = [float(np.interp(q, tt, path[:, i])) for i in range(3)]
            self.netcon.send(f"ad_cam look {g[0]:.1f} {g[1]:.1f} {g[2]:.1f}")
            return True
        return False

    def _stop_script(self):
        if self.script is not None:
            self.script.stop()
            self.script = None

    def _chests(self, keys):
        pts = [self.positions[k] + [0, 0, 40.0] for k in keys if k in self.positions]
        return np.array(pts) if pts else None

    def _grenade_pos(self, owner: str, t_start: float):
        """Position of the thrower's newest airborne grenade from GSI, if any."""
        best = None
        for g in self.grenades.values():
            if str(g.get("owner")) != owner or g.get("effecttime") not in (None, "0.0", 0, "0"):
                continue
            try:
                life = float(g.get("lifetime", 99))
            except ValueError:
                continue
            v = [float(x) for x in str(g.get("position", "")).split(",")] if g.get("position") else None
            if v and len(v) == 3 and life < 3.0 and (best is None or life < best[0]):
                best = (life, v)
        return best[1] if best else None

    def apply(self, shot: Shot, frame: LiveFrame, now: float, dry_run: bool = False):
        from .freecam import Crane, TripodFollow
        if dry_run:
            self.kind = shot.kind
            return
        if self.hlae:
            if shot.kind in (NADE, WIDE) and self._hlae_apply(shot, now):
                return
            if self.kind in (NADE, WIDE):
                self.netcon.send("ad_cam off")               # back to CS2's own camera
                self.shot_id = None
                self.track_sent = (None, 0.0)
        sid = (shot.kind, shot.player, json.dumps(shot.angle, sort_keys=True) if shot.angle else None)
        if shot.kind in (NADE, WIDE):
            if self.shot_id != sid:
                self._stop_script()
                name = frame.names[frame.keys.index(shot.player)] if shot.player in frame.keys else None
                if shot.kind == NADE:
                    owner = shot.player
                    mv = TripodFollow(self.fc, shot.nade, live_pos=lambda: self._grenade_pos(owner, now))
                else:
                    keys = list(shot.angle["focus"])
                    mv = Crane(self.fc, lambda: self._chests(keys), rise=shot.angle.get("crane", 120.0),
                               hold_s=6.0, map_name=self.map_name)
                # the free camera starts at the spectated player's view: cut there only if needed
                mv.launch = None if frame.spectating == shot.player and self.kind == POV else (name, 0.12)
                self.script = mv
                mv.start()
                self.kind, self.shot_id = shot.kind, sid
            return
        self._stop_script()
        if shot.player is None:
            return
        eff = shot.kind
        if shot.kind == CHASE:
            # CS2's chase camera sits behind the player and collides with walls: next to a wall / corner it
            # snaps back and forth (jitter). Blocked -> first person instead, for the rest of this shot.
            if self.chase_pov_sid != sid and self._chase_blocked(frame, shot.player):
                self.chase_pov_sid = sid
                self.log(f"[shot] chase {frame.names[frame.keys.index(shot.player)]}: wall behind -> pov")
            if self.chase_pov_sid == sid:
                eff = POV
        mode = self.modes[0] if eff == POV else self.modes[1]
        if self.kind != eff or self.shot_id is None:
            self.netcon.send(f"spec_mode {mode}")        # leave free cam first
            self.switcher.last_sent = ("", 0.0)
            self.switcher.switch(frame, shot.player, now)
            self.kind, self.shot_id = eff, sid
        elif shot.player != frame.spectating:
            self.switcher.switch(frame, shot.player, now)
        self.kind = eff

    # CS2 third-person spectator camera sits behind the view direction, a bit above the eyes
    CHASE_BACK = (64.0,)                 # only a squeezed camera jitters; a wall further back just pulls it in
    CHASE_SPREAD_DEG = 15.0

    def _chase_blocked(self, frame: LiveFrame, key) -> bool:
        """True if map geometry is inside the chase camera's space behind this player (wall, corner, crate)."""
        from .mapstate import visibility
        vc = visibility(self.map_name or "")
        if vc is None or key not in frame.keys:
            return False
        r = frame.raw[frame.keys.index(key)]
        eye = np.array([r[R["x"]], r[R["y"]], r[R["z"]] + 64.0])
        f = np.array([r[R["fx"]], r[R["fy"]]], float)
        if not np.isfinite(f).all() or np.linalg.norm(f) < 1e-3:
            return False
        yaw = np.arctan2(f[1], f[0]) + np.pi                       # looking backwards
        src, dst = [], []
        for d in self.CHASE_BACK:
            for da in (-self.CHASE_SPREAD_DEG, 0.0, self.CHASE_SPREAD_DEG):
                a = yaw + np.radians(da)
                src.append(eye)
                dst.append(eye + [d * np.cos(a), d * np.sin(a), 16.0])
        vis = np.asarray(vc.is_visible_many(np.array(src), np.array(dst)))
        return not bool(vis.all())


LIVE_LOGS = Path(__file__).resolve().parents[2] / "logs" / "live"


def run_live(models_dir: str, fallback: str | None = None, gsi_port: int = 3000, netcon_port: int = 2121,
             spec_cmd: str | None = None, record: str | None = None,
             playdemo: str | None = None, min_dwell: float | None = None,
             switch_cost: float | None = None, device: str = "cpu", dry_run: bool = False,
             steadycam: int = 2, view_port: int = 8060, open_view: bool = True,
             shots: bool = True, spec_modes=(2, 3, 4), highlights_dir: str | None = "highlights",
             connect: str | None = None, connect_password: str | None = None, force_map: str | None = None):
    """One set of weights per map: the model is chosen from the GSI map name.

    device defaults to CPU on purpose: CS2 is rendering on the GPU, and sharing it made
    inference ~4x slower (23 ms vs 5 ms per step) and competed with the game's frames.
    dry_run scores and prints decisions but never moves the camera (baseline comparison).
    view_port serves a localhost page with status, per-player values and the console.
    connect: GOTV address (ip:port) CS2 is told to connect to once it is up (from the main menu).
    force_map: always use this map's model (e.g. de_nuke), whatever map name GSI reports."""
    from .liveview import LiveView, is_spam

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))   # leave CPU for CS2 too

    view = LiveView(view_port).start() if view_port else None
    # every session's log (and the optional GSI recording) goes to logs/live/<date_time>[_<tag>].*
    from datetime import datetime
    LIVE_LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S") + (f"_{force_map}" if force_map else "")
    log_path = LIVE_LOGS / f"{stamp}.log"
    log_file = open(log_path, "a", encoding="utf-8")
    if record and not Path(record).is_absolute() and Path(record).parent == Path("."):
        record = str(LIVE_LOGS / f"{stamp}_{Path(record).name}")

    def say(msg: str, warn: bool = False):
        print(msg, flush=True)
        log_file.write(f"{datetime.now():%H:%M:%S} {'! ' if warn else ''}{msg}\n")
        log_file.flush()
        if view:
            view.log("director", ("! " if warn else "") + msg.strip())

    say(f"session log: {log_path}" + (f"  (GSI recording: {record})" if record else ""))
    if view:
        say(f"live view: http://127.0.0.1:{view_port}")
        if open_view:
            import webbrowser
            webbrowser.open(f"http://127.0.0.1:{view_port}")

    bank = MapModels(models_dir, device, fallback)
    say(f"per-map models in {models_dir}: {bank.available() or 'none'}"
        f"{'' if not fallback else f'  (fallback {fallback})'}  on {device}"
        f"{'  [DRY RUN: camera commands are NOT sent]' if dry_run else ''}")

    def director_cfg(ck):
        dcfg = DirectorConfig(**ck.get("director", {}))
        if min_dwell is not None:
            dcfg.min_dwell_s = min_dwell
        if switch_cost is not None:
            dcfg.switch_cost = switch_cost
        return dcfg

    path, changed = install_gsi(gsi_port)
    if changed:
        say(f"[gsi] installed {path} - restart CS2 once so it picks up the GSI config", warn=True)
    server = GSIServer(port=gsi_port).start()
    say(f"[gsi] listening on 127.0.0.1:{gsi_port}")

    netcon = Netcon(port=netcon_port)
    if view:
        netcon.on_line = lambda ln: None if is_spam(ln) else view.log("cs2", ln)
        view.set(status={"msg": f"waiting for CS2 netcon on :{netcon_port}", "dry_run": dry_run, "device": device})
    netcon.wait_connect()
    say(f"[netcon] connected to CS2 on :{netcon_port}")
    # HLTV demos lack per-tick user commands, so first-person playback jitters; CS2's demo
    # steadycam smooths it (0 off, 1 remove roll, 2 steadycam). CS2's own director stays off.
    setup = [f"cl_demo_steadycam_enable {steadycam}", "spec_autodirector 0"]
    for cmd in setup:
        netcon.send(cmd)
    say(f"[netcon] {'; '.join(setup)}")
    # playdemo is sent once CS2 is actually up (first GSI payload), and re-sent if no map has
    # loaded 30 s later - sent at connect time it is silently dropped while CS2 is still booting.
    demo_sent_at, demo_tries = None, 0
    conn_sent_at, conn_tries = None, 0

    switcher = CameraSwitcher(netcon, [spec_cmd] if spec_cmd else SPEC_TEMPLATES, log=say)
    camera = ShotCamera(netcon, switcher, tuple(spec_modes), log=say)
    camera.shot_id = None
    hl = replay = None
    if highlights_dir:
        from datetime import date
        from .highlights import Highlights, ReplayBuffer
        replay = ReplayBuffer(Path(highlights_dir) / date.today().isoformat(), log=say)
        if replay.start():
            hl = Highlights(replay, log=say)
    hlae_js = str(Path(__file__).with_name("hlae") / "autodirector_cam.js").replace("\\", "/")

    def check_hlae():
        """(Re)load the HLAE camera script - CS2 may have been restarted with or without HLAE."""
        camera.hlae = False
        ok = shots and camera.load_hlae(hlae_js)
        if planner is not None:
            planner.cfg.hlae = camera.hlae
        say("[hlae] camera override loaded: instant free-camera cuts" if ok else
            "[hlae] not available (CS2 not launched via `autodirector hlae`): free-cam shots start at players",
            warn=not ok)
        return getattr(netcon, "generation", 0)

    planner = None
    hlae_gen = check_hlae()
    clock = GameClock()

    def full_buy_of(frame) -> bool:
        """Both sides can afford a full buy (money + equipment per side >= ShotConfig.full_buy_value)."""
        if planner is None:
            return False
        team = frame.raw[:, R["team_ct"]] > 0.5
        val = frame.raw[:, R["team_money"]] + frame.raw[:, R["team_equip"]]
        sides = [val[[i for i, k in enumerate(frame.keys) if k and team[i] == s]] for s in (False, True)]
        return all(len(v) and float(v.max()) >= planner.cfg.full_buy_value for v in sides)
    from .constants import WEAPON_CLASS_ID, WEAPON_CLASSES
    from .nades import LineupTracker, nade_kind
    lineup_tr = LineupTracker()
    is_nade = np.array(WEAPON_CLASS_ID) == WEAPON_CLASSES.index("grenade")
    planner, shot, last_shot_kind = None, None, None
    cur_map, net, director, state, src = None, None, None, LiveState(), None
    rec = open(record, "a", encoding="utf-8") if record else None
    last_print = last_view = last_unc = 0.0
    last_count = -1
    last_target, last_cut = None, "–"
    unc = None
    gsi_times: deque = deque(maxlen=40)
    status = {"dry_run": dry_run, "device": device}
    say("waiting for game state... (spectate a match or play a demo)")
    try:
        while True:
            if not server.new.wait(timeout=2.0):
                if time.monotonic() - last_print > 5:
                    say(f"no GSI data yet (received {server.count} payloads)")
                    last_print = time.monotonic()
                    if view:
                        view.set(status=status | {"msg": "no game state from CS2 (paused / menu?)"})
                continue
            server.new.clear()
            payload = server.latest
            if server.count == last_count or payload is None:
                continue
            last_count = server.count
            now = time.monotonic()
            gnow = clock.update(payload, now)          # game time (demo speed / pauses), see GameClock
            gsi_times.append(now)
            if rec:
                rec.write(json.dumps({"t": now, "p": payload}) + "\n")
            mname = ((payload.get("map") or {}).get("name") or "")
            if playdemo and not mname and demo_tries < 3 and (demo_sent_at is None or now - demo_sent_at > 30):
                netcon.send(f"playdemo {playdemo}")
                demo_sent_at, demo_tries = now, demo_tries + 1
                say(f"[netcon] playdemo {playdemo}" + (f" (retry {demo_tries - 1})" if demo_tries > 1 else ""))
            if connect and not mname and conn_tries < 2 and (conn_sent_at is None or now - conn_sent_at > 45):
                cast = connect.lower().startswith(("http://", "https://"))      # CSTV / HLTV broadcast url
                if connect_password and not cast:
                    netcon.send(f'password "{connect_password}"')
                netcon.send(f'playcast "{connect}"' if cast else f"connect {connect}")
                conn_sent_at, conn_tries = now, conn_tries + 1
                say(f"[netcon] {'playcast' if cast else 'connect'} {connect} ({'CSTV broadcast' if cast else 'GOTV'})"
                    + (" (retry)" if conn_tries > 1 else ""))
            if not mname:                       # main menu: nothing to direct, no fallback model
                if cur_map != "":
                    cur_map, net = "", None
                    status |= {"map": "menu", "model": None}
                    say("in main menu - waiting for a demo / match to load")
                if view and now - last_view > 0.5:
                    last_view = now
                    view.set(status=status | {"msg": "main menu"}, players=[])
                continue
            if getattr(netcon, "generation", 0) != hlae_gen:          # CS2 reconnected (maybe restarted)
                say("[netcon] CS2 reconnected - re-checking HLAE")
                camera.kind, camera.shot_id = None, None
                hlae_gen = check_hlae()
            if mname != cur_map:
                got = bank.get(force_map or mname)
                if force_map and mname and force_map != mname:
                    say(f"[{mname}] using the {force_map} model as chosen (the server is on {mname})", warn=True)
                cur_map = mname
                if got is None:
                    net = None
                    say(f"[{mname or 'menu'}] no model for this map"
                        + (f" (train it: autodirector train --map {mname})" if mname else ""), warn=bool(mname))
                else:
                    net, ck, src = got
                    director = Director(director_cfg(ck))
                    state = LiveState(getattr(net, "hist_offsets", []))
                    say(f"[{mname}] using {src} (release {ck.get('release', 'untagged')}); director {director.cfg}")
                    angles = load_angles(models_dir, mname) if shots else None
                    from .shots import ShotConfig
                    planner = ShotPlanner(angles, ShotConfig(hlae=camera.hlae)) if shots else None
                    camera.kind = None
                    say(f"[{mname}] shots: " + ("POV + chase" + (f" + wide ({len(angles['zones'])} fight zones)"
                                                if angles and planner.cfg.use_wide else "") if shots else "POV only"))
                status |= {"map": mname or "menu", "model": str(src) if net is not None else None}
            rnd = (payload.get("map") or {}).get("round")
            if net is None:
                continue
            frame = state.update(payload, gnow)
            if frame is not None and hl is not None:
                try:
                    hl.update(frame, payload, time.time(), gnow)
                except Exception as ex:          # never let replays break directing
                    say(f"[replay] {ex!r}", warn=True)
            if frame is None:
                if now - last_print > 3:
                    say("GSI has no 'allplayers' - you must be SPECTATING (demo / GOTV / dead)", warn=True)
                    last_print = now
                continue
            status |= {"phase": frame.phase, "round": rnd,
                       "gsi_hz": (len(gsi_times) - 1) / max(gsi_times[-1] - gsi_times[0], 1e-6) if len(gsi_times) > 1 else None}
            # refresh before the freezetime branch: buy-time shots pick their subjects from these, and stale
            # end-of-last-round positions put e.g. a T who died at CT spawn into the CT spawn shot
            camera.map_name = frame.map_name
            camera.grenades = payload.get("grenades") or {}
            camera.names = {k: n for k, n in zip(frame.keys, frame.names) if k}
            camera.sides = {k: "CT" if frame.raw[i, R["team_ct"]] > 0.5 else "T" for i, k in enumerate(frame.keys) if k}
            camera.positions = {k: frame.raw[i, R["x"]:R["z"] + 1].astype(float) for i, k in enumerate(frame.keys)
                                if k and frame.raw[i, R["alive"]] > 0.5}
            if not frame.active:
                director.reset()
                last_target = None
                if planner is not None:
                    if frame.phase in ("freezetime", "warmup"):
                        planner.reset()
                    shot = planner.step(gnow, frame.phase or "freezetime", None, None, frame.raw[:, 0] > 0.5,
                                        frame.raw[:, R["x"]:R["z"] + 1], frame.raw[:, R["team_ct"]],
                                        keys=frame.keys, full_buy=full_buy_of(frame))
                    tag = (shot.kind, shot.why)
                    if tag != last_shot_kind:
                        say(f"[shot] {shot.kind} ({shot.why})")
                    last_shot_kind = tag
                    camera.apply(shot, frame, gnow, dry_run)
                if now - last_print > 3:
                    say(f"[{frame.map_name}] phase={frame.phase or '?'} - idle until the round goes live")
                    last_print = now
                if view and now - last_view > 0.25:
                    last_view = now
                    view.set(status=status | {"msg": f"idle ({frame.phase or '?'})"})
                continue
            inp = (torch.from_numpy(frame.raw[None]).to(device),
                   torch.from_numpy(frame.wpn[None]).to(device),
                   torch.from_numpy(frame.glob[None]).to(device),
                   torch.tensor([frame.map_id], device=device),
                   *((torch.from_numpy(frame.hist_raw[None]).to(device),
                      torch.from_numpy(frame.hist_glob[None]).to(device)) if frame.hist_raw is not None else ()))
            t_inf = time.perf_counter()
            with torch.no_grad():
                W, aux, _ = net(*inp)
            infer_ms = (time.perf_counter() - t_inf) * 1000
            W = W[0].float().cpu().numpy()
            P = torch.sigmoid(aux[0].float()).cpu().numpy()          # [players, kill@1,2,4,8 s | death@1,2,4,8 s]
            alive = frame.raw[:, 0] > 0.5
            switcher.observe(frame, gnow)
            if camera.kind in (None, POV, CHASE) and frame.spectating:
                director.observe_current(frame.spectating, gnow)
            team = frame.raw[:, R["team_ct"]]
            for k, v in frame.events or ():
                kn = frame.names[frame.keys.index(k)] if k in frame.keys else "world"
                vn = frame.names[frame.keys.index(v)] if v in frame.keys else v
                say(f"[kill] {kn} -> {vn}")
            target = director.step(gnow, frame.keys, W, alive, team, frame.events or ())
            if target and target != last_target:
                ti = frame.keys.index(target)
                ci = frame.keys.index(frame.spectating) if frame.spectating in frame.keys else None
                why = (f"{director.reason}: score {W[ti]:+.3f}" + (f" vs {frame.names[ci]} {W[ci]:+.3f}" if ci is not None else "")
                       + f", kill≤2s {P[ti, 1]:.0%}, death≤2s {P[ti, 5]:.0%}")
                last_cut = frame.names[ti]
                say(("[dry-run] would cut to " if dry_run else "cut to ") + f"{frame.names[ti]} ({why})")
                last_target = target
            if planner is not None:
                lineups = lineup_tr.update(gnow, frame.keys, is_nade[frame.wpn],
                                           np.hypot(frame.raw[:, R["vx"]], frame.raw[:, R["vy"]]),
                                           frame.raw[:, R["ang_speed"]], alive)
                shot = planner.step(gnow, frame.phase, target, P, alive, frame.raw[:, R["x"]:R["z"] + 1],
                                    frame.raw[:, R["team_ct"]], frame.events or (), gnow < director.lock_until,
                                    lineups=lineups, throws=frame.throws or (),
                                    nade_kinds={k: nade_kind(WEAPONS[int(frame.wpn[frame.keys.index(k)])])
                                                for k in lineups}, keys=frame.keys)
                tag = (shot.kind, shot.player if shot.why.startswith("lineup") else None)
                if tag != last_shot_kind:
                    who = frame.names[frame.keys.index(shot.player)] if shot.player in frame.keys else ""
                    say(f"[shot] {shot.kind} {who}".rstrip() + f" ({shot.why})")
                    last_shot_kind = tag
                camera.apply(shot, frame, gnow, dry_run)
            elif target and target != frame.spectating and not dry_run:
                switcher.switch(frame, target, gnow)
            if now - last_unc > 0.5:
                last_unc = now
                u = mc_uncertainty(net, inp, T=4)   # display only; cheap on CPU (~25 ms)
                unc = (u["q_ale"][0].cpu().numpy(), u["q_epi"][0].cpu().numpy())
            if now - last_print > 0.5:
                last_print = now
                order = [i for i in np.argsort(-W) if alive[i]][:4]
                spec_name = frame.names[frame.keys.index(frame.spectating)] if frame.spectating in frame.keys else "-"
                top = "  ".join(f"{frame.names[i][:10]}:{W[i]:+.2f}" for i in order)
                sys.stdout.write(f"\r[{frame.map_name} {frame.phase:>6}] cam={spec_name[:14]:<14} | {top:<70}")
                sys.stdout.flush()
            if view and now - last_view > 0.25:
                last_view = now
                pos = frame.raw[:, [R["x"], R["y"], R["z"]]]
                team = frame.raw[:, R["team_ct"]]
                ranks = {i: r + 1 for r, i in enumerate([i for i in np.argsort(-W) if alive[i] and frame.keys[i]])}
                players = []
                for i, k in enumerate(frame.keys):
                    if not k:
                        continue
                    enemies = [j for j, kj in enumerate(frame.keys) if kj and alive[j] and team[j] != team[i]]
                    ed = min((float(np.linalg.norm(pos[i] - pos[j])) for j in enemies), default=None)
                    players.append({
                        "name": frame.names[i], "team": "CT" if team[i] > 0.5 else "T", "alive": bool(alive[i]),
                        "hp": int(frame.raw[i, R["health"]]), "kills": int(frame.raw[i, R["kills"]]),
                        "deaths": int(frame.raw[i, R["deaths"]]), "team_money": float(frame.raw[i, R["team_money"]]),
                        "team_equip": float(frame.raw[i, R["team_equip"]]), "weapon": WEAPONS[int(frame.wpn[i])] if alive[i] else None,
                        "score": float(W[i]), "rank": ranks.get(i), "on_cam": k == frame.spectating,
                        "target": k == target, "k2": float(P[i, 1]), "d2": float(P[i, 5]), "k8": float(P[i, 3]),
                        "d8": float(P[i, 7]), "q_ale": float(unc[0][i]) if unc is not None else None,
                        "q_epi": float(unc[1][i]) if unc is not None else None, "enemy_dist": ed})
                players.sort(key=lambda p: (not p["alive"], -(p["score"] if p["alive"] else -9)))
                held = gnow - director.since if director.current else None
                view.set(status=status | {
                    "cam": frame.names[frame.keys.index(frame.spectating)] if frame.spectating in frame.keys else "free cam",
                    "held": held, "margin": director.margin(gnow) if director.current else None, "speed": clock.rate,
                    "last_cut": last_cut, "infer_ms": infer_ms,
                    "shot": (f"{shot.kind}" + (f" zone {shot.zone}" if shot.kind == WIDE else "") + f" - {shot.why}") if shot else "pov", "msg": "directing" if not dry_run else "dry run"},
                    players=players)
    except KeyboardInterrupt:
        say("stopping")
    finally:
        server.stop()
        if replay is not None:
            replay.stop()
        if rec:
            rec.close()


def stage_demo(demo: str | Path) -> str:
    """Return a path usable by `playdemo` (relative to game/csgo), copying if needed."""
    demo = Path(demo).resolve()
    csgo = find_csgo_dir()
    if csgo is None:
        raise FileNotFoundError("CS2 not found")
    try:
        rel = demo.relative_to(csgo.resolve())
    except ValueError:
        dst_dir = csgo / "autodirector_demos"
        dst_dir.mkdir(exist_ok=True)
        dst = dst_dir / demo.name
        if not dst.exists() or dst.stat().st_size != demo.stat().st_size:
            print(f"copying demo into CS2 folder: {dst}")
            shutil.copy2(demo, dst)
        rel = dst.relative_to(csgo)
    return rel.with_suffix("").as_posix()
