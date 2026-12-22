"""CS2 Game State Integration receiver + converter to the canonical frame."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .constants import (
    BOMB_TIME_S, G, MAX_PLAYERS, N_GLOB, N_RAW, R, map_id, weapon_id,
)
from .frames import add_derived, add_team_econ
from .mapstate import DMG_WIN_S, SHOT_WIN_S, vis_masks

HISTORY_S = 1.0


class GSIServer:
    """Keeps only the most recent payload; consumers wait on `new`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 3000):
        self.latest: dict | None = None
        self.latest_t = 0.0
        self.count = 0
        self.new = threading.Event()
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n)
                self.send_response(200)
                self.end_headers()
                try:
                    outer.latest = json.loads(body)
                    outer.latest_t = time.monotonic()
                    outer.count += 1
                    outer.new.set()
                except json.JSONDecodeError:
                    pass

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer((host, port), H)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()


def _vec(s) -> list[float] | None:
    try:
        return [float(v) for v in str(s).split(",")]
    except (ValueError, AttributeError):
        return None


@dataclass
class LiveFrame:
    t: float
    active: bool               # a round is in progress (live / bomb / over)
    phase: str
    map_name: str
    map_id: int
    keys: list[str]            # steamids, padded with ""
    names: list[str]
    slots: list[int]           # GSI observer_slot per player (-1 pad)
    raw: np.ndarray            # [P, N_RAW] with derived fields filled
    wpn: np.ndarray            # [P]
    glob: np.ndarray           # [G]
    spectating: str | None     # steamid currently on screen
    hist_raw: np.ndarray | None = None   # [H, P, N_RAW] snapshots at t - k*stride, aligned to keys
    hist_glob: np.ndarray | None = None  # [H, G]
    events: list = None                  # [(killer_key | None, victim_key)] since the previous frame
    throws: list = None                  # [{key, pos, fwd, vel}] grenades released since the previous frame
    nade_count: np.ndarray | None = None # [P] grenades in inventory


class GameClock:
    """Game time from GSI: the phase countdown (phase_ends_in, 0.1 s steps) runs at game speed, so
    its slope against the wall clock is the playback rate - 1 live, 0.25 in a slowed demo, 0 when
    paused, 4 when fast-forwarding. Every time-based feature and director timing must use this,
    or a slowed demo looks like players stopped moving."""

    def __init__(self, window_s: float = 1.5):
        self.window_s = window_s
        self.samples: deque[tuple[float, float]] = deque()
        self.phase = None
        self.rate = 1.0
        self.game = 0.0
        self.last_wall: float | None = None

    def update(self, payload: dict, wall: float) -> float:
        pc = payload.get("phase_countdowns") or {}
        phase = pc.get("phase")
        try:
            ends = float(pc.get("phase_ends_in"))
        except (TypeError, ValueError):
            ends = None
        if phase != self.phase:
            self.samples.clear()
            self.phase = phase
        if ends is not None:
            self.samples.append((wall, ends))
            while self.samples and wall - self.samples[0][0] > self.window_s:
                self.samples.popleft()
            if len(self.samples) >= 4 and self.samples[-1][0] - self.samples[0][0] >= 0.5:
                w = np.array([x[0] for x in self.samples])
                e = np.array([x[1] for x in self.samples])
                if np.ptp(e) == 0 and w[-1] - w[0] >= 1.2:
                    self.rate = 0.0                                   # countdown frozen: paused
                elif np.ptp(e) > 0:
                    slope = np.polyfit(w - w[0], e, 1)[0]
                    self.rate = float(np.clip(-slope, 0.0, 8.0))
        if self.last_wall is not None:
            self.game += self.rate * max(0.0, wall - self.last_wall)
        self.last_wall = wall
        return self.game


class KillTracker:
    """GSI has no kill feed: infer kills from match_stats deltas. A death (deaths +1) is paired
    with an enemy whose kill counter went up, nearest first; the two counters can land in
    different payloads, so both wait up to `window_s` for a partner."""

    def __init__(self, window_s: float = 0.6):
        self.window_s = window_s
        self.prev: dict[str, tuple[int, int]] = {}
        self.victims: list[tuple[float, str]] = []
        self.killers: list[tuple[float, str]] = []

    def reset(self):
        self.prev.clear()
        self.victims.clear()
        self.killers.clear()

    def update(self, now: float, stats: dict[str, tuple[int, int, str, np.ndarray]]) -> list:
        """stats: sid -> (kills, deaths, team, position)."""
        for sid, (k, d, team, pos) in stats.items():
            pk, pd = self.prev.get(sid, (k, d))
            self.killers += [(now, sid)] * max(0, k - pk)
            self.victims += [(now, sid)] * max(0, d - pd)
            self.prev[sid] = (k, d)
        events, left = [], []
        for tv, v in self.victims:
            if v not in stats:
                continue
            vteam, vpos = stats[v][2], stats[v][3]
            cands = [i for i, (_, kk) in enumerate(self.killers)
                     if kk != v and kk in stats and stats[kk][2] != vteam]
            if cands:
                i = min(cands, key=lambda i: float(np.linalg.norm(stats[self.killers[i][1]][3] - vpos)))
                events.append((self.killers.pop(i)[1], v))
            elif now - tv > self.window_s:
                events.append((None, v))       # world / bomb / unpaired
            else:
                left.append((tv, v))
        self.victims = left
        self.killers = [(t, k) for t, k in self.killers if now - t <= self.window_s]
        return events


class LiveState:
    def __init__(self, hist_offsets=(), hist_stride_s: float | None = None):
        from .constants import as_offsets
        self.hist: deque[tuple[float, dict[str, tuple[np.ndarray, int]]]] = deque()
        self.plant_t: float | None = None
        # processed frames of the current round, for the model's temporal window
        self.offsets = as_offsets(hist_offsets, hist_stride_s)
        self.hist_len = len(self.offsets)
        self.proc: deque[tuple[float, dict[str, np.ndarray], np.ndarray]] = deque()
        self.kills = KillTracker()
        self.prev_nades: dict[str, int] = {}
        # map state (mapstate.py): gunfire / damage windows and line of sight
        self.shot_log: dict[str, deque] = {}
        self.dealt_log: dict[str, deque] = {}
        self.hp_log: dict[str, deque] = {}
        self.prev_ammo: dict[str, tuple[str, int]] = {}
        self.prev_dealt: dict[str, int] = {}
        self.prev_hp: dict[str, float] = {}
        self.prev_rows: dict[str, np.ndarray] = {}

    def _history(self, now: float, keys: list[str]):
        """Same lookup as dataset.history_index: latest frame at or before now - offset in
        this round, else the round's first frame."""
        H = self.hist_len
        hr = np.zeros((H, MAX_PLAYERS, N_RAW), np.float32)
        hg = np.zeros((H, N_GLOB), np.float32)
        times = [p[0] for p in self.proc]
        for k, o in enumerate(self.offsets):
            j = int(np.searchsorted(times, now - o + 1e-6, side="right")) - 1
            _, rows, g = self.proc[max(j, 0)]
            for si, key in enumerate(keys):
                if key in rows:
                    hr[k, si] = rows[key]
            hg[k] = g
        return hr, hg

    def update(self, payload: dict, now: float | None = None) -> LiveFrame | None:
        now = time.monotonic() if now is None else now
        allp = payload.get("allplayers")
        if not allp:
            return None
        mp = payload.get("map", {}) or {}
        pc = payload.get("phase_countdowns", {}) or {}
        phase = pc.get("phase", "") or (payload.get("round", {}) or {}).get("phase", "")
        try:
            ends = float(pc.get("phase_ends_in", 0) or 0)
        except ValueError:
            ends = 0.0

        glob = np.zeros(N_GLOB, np.float32)
        if phase in ("bomb", "defuse"):
            if self.plant_t is None:
                self.plant_t = now - (BOMB_TIME_S - ends if phase == "bomb" else 0.0)
            glob[G["phase_bomb"]] = 1.0
            glob[G["phase_remaining"]] = max(0.0, BOMB_TIME_S - (now - self.plant_t))
        else:
            self.plant_t = None
            if phase == "live":
                glob[G["phase_live"]] = 1.0
                glob[G["phase_remaining"]] = ends
            elif phase == "over":
                glob[G["phase_over"]] = 1.0
        active = phase in ("live", "bomb", "defuse", "over")

        bomb = payload.get("bomb", {}) or {}
        bpos = _vec(bomb.get("position")) if bomb.get("position") else None
        if bpos and len(bpos) == 3:
            glob[[G["bomb_x"], G["bomb_y"], G["bomb_z"]]] = bpos
            glob[G["bomb_known"]] = 1.0
        bomb_holder = str(bomb.get("player")) if bomb.get("state") in ("carried", "planting") else None
        bomb_actor = (str(bomb.get("player")), bomb.get("state")) if bomb.get("state") in ("planting", "defusing") else None

        rows: dict[str, tuple[np.ndarray, int]] = {}
        meta = {}
        stats = {}
        for sid, p in allp.items():
            team = p.get("team")
            if team not in ("T", "CT"):
                continue
            st = p.get("state", {}) or {}
            raw = np.zeros(N_RAW, np.float32)
            hp = float(st.get("health", 0) or 0)
            pos = _vec(p.get("position")) or [0.0, 0.0, 0.0]
            fwd = _vec(p.get("forward")) or [1.0, 0.0, 0.0]
            weapons = (p.get("weapons") or {}).values()
            active_w = next((w.get("name") for w in weapons if w.get("state") in ("active", "reloading")), None)
            has_c4 = any(w.get("name") == "weapon_c4" for w in weapons)
            n_nades = sum(int(w.get("ammo_reserve", 1) or 1) for w in weapons if w.get("type") == "Grenade")
            raw[R["alive"]] = float(hp > 0)
            raw[R["team_ct"]] = float(team == "CT")
            raw[[R["x"], R["y"], R["z"]]] = pos
            raw[[R["fx"], R["fy"], R["fz"]]] = fwd
            raw[R["health"]] = hp
            raw[R["armor"]] = float(st.get("armor", 0) or 0)
            raw[R["helmet"]] = float(bool(st.get("helmet")))
            raw[R["defuser"]] = float(bool(st.get("defusekit")))
            raw[R["flashed"]] = float(st.get("flashed", 0) or 0) / 255.0
            raw[R["has_bomb"]] = float((has_c4 or bomb_holder == sid) and hp > 0)
            if bomb_actor and bomb_actor[0] == sid and hp > 0:
                raw[R["planting" if bomb_actor[1] == "planting" else "defusing"]] = 1.0
            raw[R["money"]] = float(st.get("money", 0) or 0)
            raw[R["equip"]] = float(st.get("equip_value", 0) or 0)
            w = weapon_id(active_w) if hp > 0 else 0
            if hp <= 0:
                raw[[R["fx"], R["fy"], R["fz"]]] = 0.0
            rows[sid] = (raw, w)
            meta[sid] = (team, p.get("name", sid), int(p.get("observer_slot", -1)), n_nades)
            # gunfire: the active gun's magazine dropped (reloads refill it, so only drops count)
            act = next((w for w in weapons if w.get("state") in ("active", "reloading")), None)
            if act is not None and hp > 0 and "ammo_clip" in act:
                raw[R["clip"]] = float(act.get("ammo_clip") or 0)
                raw[R["reserve"]] = float(act.get("ammo_reserve") or 0)
                raw[R["reloading"]] = float(act.get("state") == "reloading")
            if act is not None and "ammo_clip" in act and hp > 0:
                cur = (str(act.get("name")), int(act.get("ammo_clip") or 0))
                prev = self.prev_ammo.get(sid)
                if prev and prev[0] == cur[0] and cur[1] < prev[1]:
                    self.shot_log.setdefault(sid, deque()).append((now, prev[1] - cur[1]))
                self.prev_ammo[sid] = cur
            dealt = int(st.get("round_totaldmg", 0) or 0)
            pd_ = self.prev_dealt.get(sid, dealt)
            if dealt > pd_:
                self.dealt_log.setdefault(sid, deque()).append((now, dealt - pd_))
            self.prev_dealt[sid] = dealt
            php = self.prev_hp.get(sid, hp)
            if hp < php:
                self.hp_log.setdefault(sid, deque()).append((now, php - hp))
            self.prev_hp[sid] = hp
            for lg, win in ((self.shot_log, SHOT_WIN_S), (self.dealt_log, DMG_WIN_S), (self.hp_log, DMG_WIN_S)):
                q = lg.get(sid)
                while q and now - q[0][0] >= win - 1e-6:   # (t - win, t], as in mapstate windows
                    q.popleft()
            raw[R["shots_1s"]] = float(sum(n for _, n in self.shot_log.get(sid, ())))
            raw[R["dmg_dealt_2s"]] = float(sum(n for _, n in self.dealt_log.get(sid, ())))
            raw[R["dmg_taken_2s"]] = float(sum(n for _, n in self.hp_log.get(sid, ())))
            ms = p.get("match_stats") or {}
            raw[R["kills"]] = float(ms.get("kills", 0) or 0)
            raw[R["deaths"]] = float(ms.get("deaths", 0) or 0)
            stats[sid] = (int(ms.get("kills", 0) or 0), int(ms.get("deaths", 0) or 0), team,
                          np.asarray(pos, np.float32))
        events = self.kills.update(now, stats)

        self.hist.append((now, rows))
        while self.hist and now - self.hist[0][0] > HISTORY_S:
            self.hist.popleft()

        keys = sorted(rows, key=lambda k: (meta[k][0] != "T", k))[:MAX_PLAYERS]
        Tn = len(self.hist)
        win = np.zeros((Tn, MAX_PLAYERS, N_RAW), np.float32)
        times = np.array([h[0] for h in self.hist], np.float64)
        for ti, (_, hrows) in enumerate(self.hist):
            for si, k in enumerate(keys):
                if k in hrows:
                    win[ti, si] = hrows[k][0]
        add_derived(times, win)
        raw_now = add_team_econ(win[-1])
        # line of sight on the map mesh, blocked by active smokes (GSI "grenades" block)
        smokes = []
        for g in (payload.get("grenades") or {}).values():
            if str(g.get("type")) == "smoke":
                try:
                    if float(g.get("effecttime", 0) or 0) > 0:
                        v = _vec(g.get("position"))
                        if v and len(v) == 3:
                            smokes.append([v[0], v[1], v[2] + 40.0])
                except ValueError:
                    pass
        if active:
            from .navdist import walk_dists
            w0 = R["walk_0"]
            raw_now[:, w0:w0 + MAX_PLAYERS] = walk_dists(mp.get("name", ""), raw_now[None])[0]
            raw_now[:, R["vis_mask"]] = vis_masks(mp.get("name", ""), raw_now[None],
                                                  [np.array(smokes, np.float64).reshape(-1, 3)])[0]
        wpn = np.zeros(MAX_PLAYERS, np.int64)
        nade_count = np.zeros(MAX_PLAYERS, np.int64)
        for si, k in enumerate(keys):
            wpn[si] = rows[k][1]
            nade_count[si] = meta[k][3]
        from .mapstate import fill_clip_frac
        fill_clip_frac(raw_now, wpn)
        # grenade released: inventory count dropped while alive; use the state just before release
        throws = []
        for si, k in enumerate(keys):
            if raw_now[si, R["alive"]] > 0.5 and nade_count[si] < self.prev_nades.get(k, nade_count[si]):
                pr = self.prev_rows.get(k, raw_now[si])
                throws.append({"key": k, "pos": pr[[R["x"], R["y"], R["z"]]].copy(),
                               "fwd": pr[[R["fx"], R["fy"], R["fz"]]].copy(),
                               "vel": pr[[R["vx"], R["vy"], R["vz"]]].copy()})
        self.prev_nades = {k: int(nade_count[si]) for si, k in enumerate(keys)}
        self.prev_rows = {k: raw_now[si].copy() for si, k in enumerate(keys)}

        hist_raw = hist_glob = None
        if self.hist_len:
            if not active:
                self.proc.clear()
            else:
                if self.proc:
                    hist_raw, hist_glob = self._history(now, keys)
                else:  # first frame of the round: history = this frame (as in training)
                    hist_raw = np.repeat(raw_now[None], self.hist_len, 0)
                    hist_glob = np.repeat(glob[None], self.hist_len, 0)
                self.proc.append((now, {k: raw_now[si].copy() for si, k in enumerate(keys)}, glob.copy()))
                keep = max(self.offsets) + 0.5
                while self.proc and now - self.proc[0][0] > keep:
                    self.proc.popleft()

        spec = None
        pl = payload.get("player") or {}
        prov = payload.get("provider") or {}
        if pl.get("steamid") and pl.get("steamid") != prov.get("steamid"):
            spec = str(pl.get("steamid"))

        pad = MAX_PLAYERS - len(keys)
        return LiveFrame(
            t=now, active=active, phase=phase, map_name=mp.get("name", ""), map_id=map_id(mp.get("name")),
            keys=keys + [""] * pad, names=[meta[k][1] for k in keys] + [""] * pad,
            slots=[meta[k][2] for k in keys] + [-1] * pad,
            raw=raw_now, wpn=wpn, glob=glob, spectating=spec,
            hist_raw=hist_raw, hist_glob=hist_glob, events=events, throws=throws, nade_count=nade_count,
        )
