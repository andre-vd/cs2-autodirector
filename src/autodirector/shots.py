"""Shot types on top of the player director: POV most of the time, wide fixed angles and a
third-person chase cam to fill downtime.

POV is where kills are captured, so the planner only leaves it when the model says nothing
is about to happen (every alive player's kill/death probability within 2 s is low and no
kill just happened), and it cuts straight back the moment that changes.

  hot      = max P(kill <= 2 s) >= hot_kill or max P(death <= 2 s) >= hot_death,
             or a kill in the last hot_after_kill_s, or the director is following a killer
  quiet    = not hot for quiet_s
  freeze   = between rounds: wide shots of the busiest zones, rotating
  over     = round end: chase cam on whoever the director holds (the round winner's last fight)
  live     = POV; when quiet and the POV has run >= pov_min_s: a wide of the zone the closest
             enemy pair is converging on (if one is near), else a chase cam; each filler shot
             lasts at most fill_max_s, and POV runs >= pov_min_s between fillers
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

POV, CHASE, WIDE, NADE = "pov", "chase", "wide", "nade"


@dataclass
class ShotConfig:
    # tuned on Cache val (scripts/shots_report.py): ~81% POV, 12% wide, 7% chase;
    # capture -0.2 pt, on-player >=3 s before a kill -1.3 pt vs POV only
    enabled: bool = True
    # fixed wide angles need spec_goto, which (CS2, Nov 2026) turns the free camera but does not
    # move it; until that works, quiet stretches use the chase cam instead
    # wide = free camera flown from a nearby player to a verified spot (<map>.angles.json "cams",
    # from camspots.py) overlooking the zone where the fight is converging
    use_wide: bool = True
    wide_quiet_s: float = 4.0
    crane: float = 120.0
    # HLAE camera override available (live.py detects it): wides cut straight to verified spots
    # and grenades to a camera that sees the whole arc - no travel, no player anchoring
    hlae: bool = False
    nade_vis_min: float = 0.8      # tripod follow needs a clear view of >= 80% of the arc, else 3rd person
    hot_kill: float = 0.06
    hot_death: float = 0.12
    hot_after_kill_s: float = 3.0
    quiet_s: float = 3.0
    pov_min_s: float = 8.0
    fill_max_s: float = 4.0
    wide_hold_s: float = 6.0
    freeze_wide_s: float = 5.0
    zone_reach: float = 1.6       # converging pair midpoint within zone_reach * radius
    chase_over: bool = True
    over_pov_s: float = 3.0       # round end: stay in first person this long before chase / cinematic
    # grenade cam: a quiet lineup (grenade out, still, steady aim) gets the thrower's POV; on
    # release the free camera pans along the predicted arc, holds on the landing, cuts back
    # the bar is high on purpose (Cache val: ~2.5 per game): long lineups of smokes / molotovs,
    # thrown far, after a genuinely dead stretch, at most one per round
    nade_cam: bool = True
    lineup_min_s: float = 1.0
    nade_kinds: tuple = ("smoke", "molotov")
    nade_min_travel: float = 750.0
    nade_quiet_s: float = 3.0
    nade_per_round: int = 2
    nade_track_max_s: float = 1.4    # predicted arc is reliable to ~1 s (bounces aren't modelled)
    nade_hold_s: float = 0.8
    # HLAE: ride the grenade for its whole flight (the script follows the real projectile, bounces
    # included), then hold on the landing while it blooms
    ride_hold_s: float = 2.5
    # buy time / round end on full-buy rounds: cinematic spawn / zone views (HLAE)
    full_buy_value: float = 20000.0   # a side counts as full-buy when its money + equipment >= this
    spawn_shot_s: float = 5.0


@dataclass
class Shot:
    kind: str                       # pov / chase / wide
    player: str | None = None       # pov & chase
    angle: dict | None = None       # wide: {"pos": [x,y,z], "yaw", "pitch", ...}
    nade: dict | None = None        # nade: {"t": [T], "path": [T,3], "eye": [3], "until": s}
    zone: int | None = None
    why: str = ""

    def same(self, o: "Shot | None") -> bool:
        return (o is not None and o.kind == self.kind and o.player == self.player
                and (o.angle or {}).get("pos") == (self.angle or {}).get("pos"))


def load_angles(models_dir: str | Path, map_name: str) -> dict | None:
    """<map>.angles.json (zones, spawn spots) + <map>.cinema.json (designed shot library) if present."""
    p = Path(models_dir) / f"{map_name}.angles.json"
    res = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    c = Path(models_dir) / f"{map_name}.cinema.json"
    if c.exists():
        res = res or {"map": map_name, "zones": []}
        res["cinema"] = json.loads(c.read_text(encoding="utf-8"))
    return res


@dataclass
class ShotPlanner:
    angles: dict | None
    cfg: ShotConfig = field(default_factory=ShotConfig)

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.shot: Shot | None = None
        self.shot_t = -1e9
        self.pov_since: float | None = None   # set when the round goes live: open on a player
        self.last_hot = -1e9
        self.last_kill = -1e9
        self.freeze_i = 0
        self.zone_use: dict[int, int] = {}
        self.nade_until = -1e9
        self.lineup_seen: dict[str, tuple[float, float]] = {}   # key -> (lineup seconds, at time)
        self.nades_this_round = 0

    # -- helpers ---------------------------------------------------------------------------
    def _zones(self):
        return (self.angles or {}).get("zones", [])

    @staticmethod
    def _zdist(z: dict, p) -> float:
        """Distance used to pick the nearest zone: height counts 3x, so on stacked maps (Nuke: A above B)
        a fight matches the zone on its own floor. The reach checks stay on the horizontal distance."""
        return float(np.linalg.norm(np.subtract(z["center"], np.asarray(p, float)[:3]) * [1.0, 1.0, 3.0]))

    @staticmethod
    def _hdist(z: dict, p) -> float:
        return float(np.linalg.norm(np.subtract(z["center"][:2], np.asarray(p, float)[:2])))

    def _pick_angle(self, z: dict) -> dict | None:
        if not z["angles"]:
            return None
        n = self.zone_use.get(z["id"], 0)
        self.zone_use[z["id"]] = n + 1
        return z["angles"][n % len(z["angles"])]

    def _converging_zone(self, pos: np.ndarray, team: np.ndarray, alive: np.ndarray) -> dict | None:
        """Zone nearest the midpoint of the closest alive enemy pair, if that pair is near one."""
        idx = np.where(alive)[0]
        best, pair = 1e18, None
        for i in idx:
            for j in idx:
                if i < j and team[i] != team[j]:
                    d = float(np.linalg.norm(pos[i] - pos[j]))
                    if d < best:
                        best, pair = d, (i, j)
        if pair is None:
            return None
        mid = (pos[pair[0]] + pos[pair[1]]) / 2
        zs = [z for z in self._zones() if z.get("cams")]
        if not zs:
            return None
        z = min(zs, key=lambda z: self._zdist(z, mid))
        return z if self._hdist(z, mid) <= self.cfg.zone_reach * z["radius"] else None

    def _zone_near(self, p: np.ndarray):
        zs = [z for z in self._zones() if z.get("cams")]
        if not zs:
            return None
        z = min(zs, key=lambda z: self._zdist(z, p))
        return z if self._hdist(z, p) <= 2.5 * z["radius"] else None

    def _vc(self):
        from .mapstate import visibility
        return visibility((self.angles or {}).get("map", "")) if self.angles else None

    def _wide_plan(self, keys, pos: np.ndarray, team: np.ndarray, alive: np.ndarray, target: str | None):
        """(launch key, focus keys): a player whose spot (eyes + crane) overlooks >= 2 other players
        (a group moving in, or both sides of a coming fight - scored higher), all within one frame. The free camera starts at that player's view,
        so the cut is instant; the current camera player is preferred (no extra cut)."""
        vc = self._vc()
        if vc is None or keys is None:
            return None
        idx = [i for i, k in enumerate(keys) if k and alive[i]]
        best = None
        for i in idx:
            cam = np.asarray(pos[i], float) + [0, 0, 64.0 + self.cfg.crane]
            others = [j for j in idx if j != i]
            if not others:
                continue
            tg = np.array([np.asarray(pos[j], float) + [0, 0, 40.0] for j in others])
            d = np.linalg.norm(tg - cam, axis=1)
            vis = np.asarray(vc.is_visible_many(np.repeat(cam[None], len(tg), 0), tg)) & (d > 250) & (d < 2200)
            seen = [others[n] for n in np.where(vis)[0]]
            if len(seen) < 2:
                continue
            dv = tg[vis] - cam
            yaws = np.degrees(np.arctan2(dv[:, 1], dv[:, 0]))
            spread = np.ptp((yaws - yaws[0] + 540) % 360 - 180)
            if spread > 70:
                continue
            score = len(seen) + 2.0 * (keys[i] == target) + 0.5 * len({team[j] for j in seen})
            if best is None or score > best[0]:
                best = (score, keys[i], [keys[j] for j in seen])
        return (best[1], best[2]) if best else None

    WIDE_TYPES = ("establishing", "side", "longlens", "topdown", "corner")

    def _cinema_pick(self, pos: np.ndarray, alive: np.ndarray, near: np.ndarray, types=WIDE_TYPES):
        """Best designed shot of the cinema zone nearest `near` that sees the most alive players
        right now; rotates shot types so consecutive wides differ."""
        cin = (self.angles or {}).get("cinema") or {}
        zs = [z for z in cin.get("zones", []) if z.get("shots")]
        vc = self._vc()
        if not zs or vc is None:
            return None
        z = min(zs, key=lambda z: self._zdist(z, near))
        if self._hdist(z, near) > 2.5 * z["radius"]:
            return None
        pts = np.array([np.asarray(pos[i], float) + [0, 0, 40.0] for i in np.where(alive)[0]])
        last = getattr(self, "_last_types", [])
        best = None
        for sh in z["shots"]:
            if sh["type"] not in types:
                continue
            c = np.asarray(sh["pos"], float)
            near_pts = pts[np.linalg.norm(pts[:, :2] - np.asarray(z["center"][:2]), axis=1) < 2.5 * z["radius"]] if len(pts) else pts
            n = int(np.asarray(vc.is_visible_many(np.repeat(c[None], len(near_pts), 0), near_pts)).sum()) if len(near_pts) else 0
            sc = n + sh["score"] * 2 - (1.5 if sh["type"] in last[-2:] else 0.0)
            if best is None or sc > best[0]:
                best = (sc, sh, n)
        if best is None or best[2] == 0:
            return None
        self._last_types = (last + [best[1]["type"]])[-4:]
        return best[1]

    def _hlae_wide(self, pos: np.ndarray, team: np.ndarray, alive: np.ndarray):
        """(spot, focus point): verified spot over the zone the closest enemy pair converges on,
        the one that sees the most alive players right now."""
        vc = self._vc()
        z = self._converging_zone(pos, team, alive)
        if (self.angles or {}).get("cinema") and z is not None:
            sh = self._cinema_pick(pos, alive, np.asarray(z["center"], float))
            if sh is not None:
                return sh, np.asarray(sh["target"], float)
        if vc is None or z is None or not z.get("cams"):
            return None
        pts = [np.asarray(pos[i], float) + [0, 0, 40.0] for i in np.where(alive)[0]]
        best = None
        for cam in z["cams"]:
            c = np.asarray(cam["pos"], float)
            near = [p for p in pts if np.linalg.norm(p[:2] - np.asarray(z["center"][:2])) < 2.2 * z["radius"]]
            if not near:
                continue
            vis = np.asarray(vc.is_visible_many(np.repeat(c[None], len(near), 0), np.array(near)))
            n = int(vis.sum())
            if best is None or n > best[0]:
                focus = np.mean(np.array(near)[vis], 0) if n else np.asarray(cam["target"], float)
                best = (n, cam, focus)
        if best is None or best[0] == 0:
            return None
        return best[1], best[2]

    # dolly offsets in the arc's frame: (behind, side, up) units; the camera trails the grenade by LAG
    DOLLY = ((160, 0, 70), (100, 0, 40), (60, 140, 60), (60, -140, 60), (90, 260, 90), (90, -260, 90),
             (0, 420, 220), (0, -420, 220), (220, 0, 180), (120, 0, 140))
    DOLLY_LAG = 0.12

    def clip_arc(self, tt: np.ndarray, path: np.ndarray):
        """Cut the predicted arc where it first hits the map (the model has no collisions)."""
        vc = self._vc()
        if vc is None or len(tt) < 2:
            return tt, path
        ok = np.asarray(vc.is_visible_many(path[:-1], path[1:]))
        bad = np.where(~ok)[0]
        if len(bad):
            end = max(2, int(bad[0]) + 1)
            return tt[:end], path[:end]
        return tt, path

    def nade_dolly(self, tt: np.ndarray, path: np.ndarray):
        """Camera keyframes [(t, x, y, z)] gliding alongside the arc, every keyframe in open space
        with a clear line to the grenade and a clear segment from the previous keyframe."""
        vc = self._vc()
        if vc is None or len(tt) < 4:
            return None
        d = path[-1, :2] - path[0, :2]
        d = d / (np.linalg.norm(d) + 1e-6)
        perp = np.array([-d[1], d[0]])
        ks = np.linspace(0, tt[-1], 7)
        g = np.array([[np.interp(k, tt, path[:, i]) for i in range(3)] for k in ks])
        lagged = np.array([[np.interp(max(0.0, k - self.DOLLY_LAG), tt, path[:, i]) for i in range(3)] for k in ks])
        box = np.array([[40, 0, 0], [-40, 0, 0], [0, 40, 0], [0, -40, 0], [0, 0, 40]], float)
        for bk, sd, up in self.DOLLY:
            cams = lagged + np.r_[-d * bk + perp * sd, up]
            n = len(cams)
            a = [*np.repeat(cams, 5, 0), *cams[:-1], *cams]
            b = [*(np.repeat(cams, 5, 0) + np.tile(box, (n, 1))), *cams[1:], *g]
            ok = np.asarray(vc.is_visible_many(np.array(a), np.array(b)))
            # open space + clear flight between keyframes are hard requirements; the grenade may be
            # hidden at one keyframe (a frame or two behind a lamp post / rail is fine)
            if ok[:6 * n - 1].all() and ok[6 * n - 1:].sum() >= n - 1:
                return [(float(k), *map(float, c)) for k, c in zip(ks, cams)]
        return None

    def nade_camera(self, eye: np.ndarray, path: np.ndarray):
        """Camera pose that sees >= 90% of the predicted arc: a verified spot over the landing zone,
        a side-on position, or over the thrower's shoulder (in that order of preference)."""
        vc = self._vc()
        if vc is None:
            return None
        pts = path[:: max(1, len(path) // 16)]
        land = path[-1]
        cands = []
        for z in self._zones():
            if np.linalg.norm(np.asarray(z["center"][:2]) - land[:2]) < 1.3 * z["radius"]:
                cands += [np.asarray(c["pos"], float) for c in z.get("cams", [])]
        mid = path[len(path) // 2]
        d = path[-1, :2] - path[0, :2]
        d = d / (np.linalg.norm(d) + 1e-6)
        perp = np.array([-d[1], d[0]])
        for side in (1, -1):
            for up in (150.0, 300.0):
                cands.append(np.r_[mid[:2] + perp * side * 380, mid[2] + up])
        cands.append(eye - np.r_[d * 90, 0] + [0, 0, 40.0])
        for r_, up in ((450.0, 250.0), (650.0, 350.0), (300.0, 180.0)):        # ring around the landing
            for ang in np.radians(np.arange(0, 360, 45)):
                cands.append(np.r_[land[:2] + r_ * np.array([np.cos(ang), np.sin(ang)]), land[2] + up])
        for c in cands:
            open_ = np.asarray(vc.is_visible_many(np.repeat(c[None], 5, 0),
                                                  c + np.array([[40, 0, 0], [-40, 0, 0], [0, 40, 0], [0, -40, 0], [0, 0, 40]]))).all()
            if not open_:
                continue
            frac = float(np.asarray(vc.is_visible_many(np.repeat(c[None], len(pts), 0), pts)).mean())
            if frac >= 0.85:
                return c
        return None

    def _nade_visible(self, eye: np.ndarray, path: np.ndarray) -> float:
        vc = self._vc()
        if vc is None:
            return 1.0
        cam = eye + [0, 0, 60.0]
        pts = path[:: max(1, len(path) // 12)]
        return float(np.asarray(vc.is_visible_many(np.repeat(cam[None], len(pts), 0), pts)).mean())

    def _set(self, shot: Shot, t: float) -> Shot:
        if not shot.same(self.shot):
            self.shot, self.shot_t = shot, t
            if shot.kind == POV:
                self.pov_since = t
        elif shot.kind == POV and self.shot.player != shot.player:
            self.shot = shot
        return self.shot

    # -- main ------------------------------------------------------------------------------
    def step(self, t: float, phase: str, target: str | None, P: np.ndarray | None, alive: np.ndarray,
             pos: np.ndarray, team: np.ndarray, events=(), director_locked: bool = False,
             lineups: dict | None = None, throws=(), nade_kinds: dict | None = None, keys=None,
             full_buy: bool = False) -> Shot:
        """lineups: {key: seconds lining up}; nade_kinds: {key: 'smoke' / 'molotov' / ...} for the
        grenade each lining-up player holds; throws: releases this frame (see gsi.LiveFrame.throws)."""
        """phase: freezetime / live / bomb / defuse / over.  target: the director's player.
        P: [players, 8] aux probabilities (kill@1,2,4,8 | death@1,2,4,8)."""
        c = self.cfg
        if events:
            self.last_kill = t
        if not c.enabled:
            return self._set(Shot(POV, target, why="pov"), t)
        held = t - self.shot_t
        if phase != "over":
            self.over_since = None

        if phase in ("freezetime", "warmup", ""):
            if phase == "freezetime":
                self.round_full_buy = bool(full_buy)
            spawns = (self.angles or {}).get("spawns") or {}
            if c.hlae and full_buy and spawns:
                sides = [sd for sd in ("T", "CT") if spawns.get(sd, {}).get("cams")]
                if sides:
                    k = int(t // c.spawn_shot_s)
                    sd = sides[k % len(sides)]
                    cams = spawns[sd]["cams"]
                    cam = cams[(k // len(sides)) % len(cams)]
                    return self._set(Shot(WIDE, None, angle={"spot": cam, "focus": spawns[sd]["center"], "side": sd},
                                          why=f"buy time: {sd} spawn"), t)
            return self._set(Shot(POV, target, why="freeze"), t)
        if phase in ("freezetime", "warmup", ""):
            zones = sorted((z for z in self._zones() if z["angles"]), key=lambda z: -z["kills"])[:4]
            if not zones:
                return self._set(Shot(POV, target, why="freeze"), t)
            if self.shot is None or self.shot.kind != WIDE or held >= c.freeze_wide_s:
                z = zones[self.freeze_i % len(zones)]
                self.freeze_i += 1
                return self._set(Shot(WIDE, angle=self._pick_angle(z), zone=z["id"], why="freeze time"), t)
            return self.shot

        if phase == "over":
            if getattr(self, "over_since", None) is None:
                self.over_since = t
            if t - self.over_since < c.over_pov_s:
                # let the round-winning moment play out in first person before going third person
                return self._set(Shot(POV, target, why="round over: pov hold"), t)
        if phase == "over" and c.hlae and getattr(self, "round_full_buy", False) and target and keys is not None                 and target in keys:
            sh = self._cinema_pick(pos, np.asarray(alive, bool), np.asarray(pos[keys.index(target)], float),
                                   types=("hero", "establishing", "side", "corner"))
            if sh is not None:
                return self._set(Shot(WIDE, target, angle={"spot": sh, "focus": sh["target"]}, why=f"round over: {sh['type']}"), t)
            z = self._zone_near(np.asarray(pos[keys.index(target)], float))
            if z is not None and z.get("cams"):
                cam = max(z["cams"], key=lambda q: q["score"])
                return self._set(Shot(WIDE, target, angle={"spot": cam, "focus": cam["target"]},
                                      why="round over: wide"), t)
        if phase == "over" and c.chase_over and target:
            return self._set(Shot(CHASE, target, why="round over"), t)

        if self.pov_since is None or (self.shot is not None and self.shot.kind == WIDE
                                      and self.shot.why.startswith(("freeze time", "buy time"))):
            self.pov_since = t
            self.shot = None
        a = alive.astype(bool)
        hot = director_locked or t - self.last_kill < c.hot_after_kill_s
        if P is not None and a.any():
            hot |= float(P[a, 1].max()) >= c.hot_kill or float(P[a, 5].max()) >= c.hot_death
        if hot:
            self.last_hot = t
            self.nade_until = -1e9
        if hot or not target:
            return self._set(Shot(POV, target, why="action"), t)

        # --- grenade cam ---
        if c.nade_cam:
            calm = t - self.last_hot >= c.nade_quiet_s and self.nades_this_round < c.nade_per_round
            kinds = nade_kinds or {}
            ok_kind = lambda k: not kinds or kinds.get(k) in c.nade_kinds
            for k, secs in (lineups or {}).items():
                if ok_kind(k):
                    self.lineup_seen[k] = (secs, t)
            if self.shot is not None and t < self.nade_until and (
                    self.shot.kind == NADE or self.shot.why.endswith("(3rd person)")):
                return self.shot
            for th in throws or ():
                k = th["key"]
                secs, at = self.lineup_seen.get(k, (0.0, -1e9))
                on_thrower = self.shot is not None and self.shot.player == k and self.shot.kind == POV
                if secs >= c.lineup_min_s and t - at < 0.6 and on_thrower and calm:
                    from .nades import flight_path, load_params
                    prm = getattr(self, "_nade_prm", None) or load_params()[0]
                    self._nade_prm = prm
                    fwd = np.asarray(th["fwd"], np.float64)
                    pitch = float(np.degrees(-np.arcsin(np.clip(fwd[2], -1, 1))))
                    yaw = float(np.degrees(np.arctan2(fwd[1], fwd[0])))
                    tt, path = flight_path(th["pos"], pitch, yaw, th["vel"], prm, max_s=3.0)
                    if float(np.linalg.norm(path[-1, :2] - path[0, :2])) < c.nade_min_travel:
                        continue
                    self.nades_this_round += 1
                    if c.hlae:
                        self.nade_until = t + float(tt[-1]) + c.ride_hold_s
                        eye = np.asarray(th["pos"], np.float64) + [0, 0, 64.0]
                        return self._set(Shot(NADE, k, nade={"t": tt.tolist(), "path": path.tolist(), "eye": eye.tolist(),
                                                             "pitch0": pitch, "yaw0": yaw, "ride": True,
                                                             "until": float(tt[-1]) + c.ride_hold_s},
                                              why=f"ride grenade from {secs:.1f}s lineup"), t)
                    keep = tt <= c.nade_track_max_s
                    tt, path = tt[keep], path[keep]
                    eye0 = np.asarray(th["pos"], np.float64) + [0, 0, 64.0]
                    tt, path = self.clip_arc(tt, path)
                    dolly = self.nade_dolly(tt, path) if c.hlae else None
                    cam_pose = (np.array(dolly[0][1:]) if dolly else self.nade_camera(eye0, path)) if c.hlae else None
                    if c.hlae and cam_pose is None:
                        self.nade_until = t + float(tt[-1]) + c.nade_hold_s
                        return self._set(Shot(CHASE, k, why=f"grenade from {secs:.1f}s lineup (3rd person)"), t)
                    if not c.hlae and self._nade_visible(eye0, path) < c.nade_vis_min:
                        self.nade_until = t + float(tt[-1]) + c.nade_hold_s
                        return self._set(Shot(CHASE, k, why=f"grenade from {secs:.1f}s lineup (3rd person)"), t)
                    self.nade_until = t + float(tt[-1]) + c.nade_hold_s
                    eye = np.asarray(th["pos"], np.float64) + [0, 0, 64.0]
                    return self._set(Shot(NADE, k, nade={"t": tt.tolist(), "path": path.tolist(), "eye": eye.tolist(),
                                                         "cam": cam_pose.tolist() if cam_pose is not None else None,
                                                         "dolly": dolly if c.hlae else None,
                                                         "pitch0": pitch, "yaw0": yaw,
                                                         "until": float(tt[-1]) + c.nade_hold_s},
                                          why=f"grenade from {secs:.1f}s lineup"), t)
            if self.shot is not None and (self.shot.kind == NADE or self.shot.why.endswith("(3rd person)")):
                return self._set(Shot(POV, target, why="after grenade"), t)
            best = max((x for x in (lineups or {}).items() if x[1] >= c.lineup_min_s and ok_kind(x[0])),
                       key=lambda x: x[1], default=None) if calm else None
            if best is not None:
                return self._set(Shot(POV, best[0], why=f"lineup {best[1]:.1f}s"), t)

        cur = self.shot
        if cur is not None and cur.kind != POV:
            if held < min(c.fill_max_s, c.wide_hold_s if cur.kind == WIDE else c.fill_max_s):
                if cur.kind == CHASE and cur.player != target:
                    return self._set(Shot(CHASE, target, why=cur.why), t)
                return cur
            return self._set(Shot(POV, target, why="back to pov"), t)
        quiet = t - self.last_hot >= c.quiet_s
        if quiet and t - self.pov_since >= c.pov_min_s:
            if c.hlae and c.use_wide and t - self.last_hot >= c.wide_quiet_s:
                hw = self._hlae_wide(pos, team, a)
                if hw is not None:
                    spot, focus = hw
                    return self._set(Shot(WIDE, target, angle={"spot": spot, "focus": focus.tolist()},
                                          why=f"quiet: {spot.get('type', 'wide')} shot"), t)
            plan = (self._wide_plan(keys, pos, team, a, target)
                    if c.use_wide and not c.hlae and t - self.last_hot >= c.wide_quiet_s else None)
            if plan is not None:
                launch, focus = plan
                return self._set(Shot(WIDE, launch, angle={"focus": focus, "crane": c.crane},
                                      why=f"quiet: free cam over {len(focus)} players"), t)
            return self._set(Shot(CHASE, target, why="quiet: chase"), t)
        return self._set(Shot(POV, target, why="pov"), t)
