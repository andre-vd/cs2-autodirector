"""Steering CS2's free spectator camera over netcon.

What works in current CS2 (verified Nov 2026, demo playback):
  * spec_mode 4 = free camera; it starts where the previous view was (e.g. a player's eyes)
  * spec_goto x y z pitch yaw sets the ANGLES only - the position part is ignored
  * the camera moves like a noclip spectator: +forward/+back/+moveleft/+moveright/+moveup/
    +movedown, ~1200 u/s, accelerate 5, friction ~4 (server cvars from the demo; not changeable)
  * spec_pos prints "spec_goto x y z pitch yaw" with the current pose
So positioning = aim at the destination and fly there, closed-loop on spec_pos.
"""

from __future__ import annotations

import re
import threading
import time

import numpy as np

from .nades import aim_angles

POSE_RE = re.compile(r"spec_goto\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)")
SPEED, STOP_DIST = 1200.0, 300.0
KEYS = ("forward", "back", "moveleft", "moveright", "moveup", "movedown")


class FreeCam:
    def __init__(self, netcon, free_mode: int = 4):
        self.nc, self.free_mode = netcon, free_mode
        self.held: set[str] = set()
        self.lock = threading.Lock()

    def enter(self):
        self.nc.send(f"spec_mode {self.free_mode}")

    def launch_from(self, name: str, pov_mode: int = 2, settle: float = 0.35):
        """Free cam starts at the spectated player's view - but spec_player is ignored while
        already in free cam, so: first person first, then the player, then free cam."""
        self.nc.send(f"spec_mode {pov_mode}")
        time.sleep(0.12)
        self.nc.send(f'spec_player "{name}"')
        time.sleep(settle)
        self.enter()

    def pose(self, timeout: float = 0.35):
        n = self.nc.mark()
        self.nc.send("spec_pos")
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            for ln in self.nc.since(n):
                m = POSE_RE.search(ln)
                if m:
                    v = [float(x) for x in m.groups()]
                    return np.array(v[:3]), v[3], v[4]
            time.sleep(0.01)
        return None

    def look(self, cam, pitch, yaw):
        self.nc.send(f"spec_goto {cam[0]:.1f} {cam[1]:.1f} {cam[2]:.1f} {pitch:.2f} {yaw:.2f}")

    def look_at(self, cam, target):
        p, y = aim_angles(cam, target)
        self.look(cam, p, y)
        return p, y

    def keys(self, want: set[str]):
        """Hold exactly these movement keys."""
        with self.lock:
            for k in self.held - want:
                self.nc.send(f"-{k}")
            for k in want - self.held:
                self.nc.send(f"+{k}")
            self.held = set(want)

    def release(self):
        self.keys(set())

    def fly_to(self, target, tol: float = 40.0, tries: int = 10, look_at=None) -> float | None:
        """Fly to target (closed loop). Returns the final distance (None if no pose)."""
        target = np.asarray(target, float)
        err = None
        for _ in range(tries):
            st = self.pose()
            if st is None:
                return None
            cam = st[0]
            err = float(np.linalg.norm(target - cam))
            if err < tol:
                break
            self.look_at(cam, target)
            time.sleep(0.03)
            # push long enough to cover the distance minus the coasting (friction) distance
            push = max(0.04, (err - STOP_DIST) / SPEED) if err > STOP_DIST * 1.2 else 0.04 + err / 4000.0
            self.keys({"forward"})
            time.sleep(push)
            self.release()
            time.sleep(min(0.7, 0.25 + push * 0.5))
        self.release()
        if look_at is not None:
            st = self.pose()
            if st is not None:
                self.look_at(st[0], look_at)
        return err


def _basis(pitch: float, yaw: float):
    p, y = np.radians(pitch), np.radians(yaw)
    fwd = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])
    right = np.array([np.sin(y), -np.cos(y), 0.0])
    return fwd, right, np.array([0.0, 0.0, 1.0])


def steer_keys(delta: np.ndarray, pitch: float, yaw: float, deadband: float = 40.0) -> set[str]:
    """Movement keys that push the camera along `delta` while it looks along (pitch, yaw).
    Noclip spectator: forward/back along the view, left/right along the view's right, up/down world z."""
    if np.linalg.norm(delta) < deadband:
        return set()
    fwd, right, up = _basis(pitch, yaw)
    x, *_ = np.linalg.lstsq(np.stack([fwd, right, up], 1), delta, rcond=None)
    m = np.abs(x).max()
    keys = set()
    for v, pos, neg in zip(x, ("forward", "moveright", "moveup"), ("back", "moveleft", "movedown")):
        if abs(v) > 0.35 * m:
            keys.add(pos if v > 0 else neg)
    return keys


class CamScript(threading.Thread):
    """Runs one free-camera move in the background; stop() hands the camera back."""

    def __init__(self, fc: FreeCam, hz: float = 25.0):
        super().__init__(daemon=True)
        self.fc, self.dt = fc, 1.0 / hz
        self.stop_ev = threading.Event()
        self.cam = None
        self.ang = (0.0, 0.0)

    def stop(self):
        self.stop_ev.set()

    def _sync(self):
        st = self.fc.pose(timeout=0.12)
        if st is not None:
            self.cam = st[0]
        return self.cam

    def _look(self, target, smooth: float = 1.0):
        p, y = aim_angles(self.cam, target)
        if smooth < 1.0:
            p0, y0 = self.ang
            dy = (y - y0 + 540) % 360 - 180
            p, y = p0 + (p - p0) * smooth, y0 + dy * smooth
        self.ang = (p, y)
        self.fc.look(self.cam, p, y)

    launch: tuple | None = None        # (player name, settle s): start from this player's view

    def run(self):
        try:
            if self.launch and self.launch[0]:
                self.fc.launch_from(self.launch[0], settle=self.launch[1])
            if not self.stop_ev.is_set():
                self.script()
        finally:
            self.fc.release()


class GrenadeChase(CamScript):
    """Fly behind and above the grenade along its arc, keep it in frame, hold on the landing.
    nade: {"t", "path", "pitch0", "yaw0", "until"} from shots.ShotPlanner; live_pos() may return the
    grenade's real position (GSI 'grenades') to correct the prediction (bounces)."""

    # trailing positions relative to the grenade: (behind, side, above); first valid one wins,
    # the previous choice is kept while it stays valid (no hopping between offsets)
    OFFSETS = ((170, 0, 45), (220, 0, 140), (150, 160, 70), (150, -160, 70), (60, 0, 260), (300, 0, 220))

    def __init__(self, fc: FreeCam, nade: dict, live_pos=None, map_name: str | None = None):
        super().__init__(fc)
        self.nade, self.live_pos = nade, live_pos
        from .mapstate import visibility
        self.vc = visibility(map_name) if map_name else None
        self.choice = 0

    def _valid(self, p: np.ndarray, g: np.ndarray) -> bool:
        if self.vc is None:
            return True
        segs = [(p, g), (self.cam, p)] + [(p, p + d) for d in ([40, 0, 0], [-40, 0, 0], [0, 40, 0], [0, -40, 0], [0, 0, 40])]
        a = np.array([s[0] for s in segs], float)
        b = np.array([s[1] for s in segs], float)
        return bool(np.asarray(self.vc.is_visible_many(a, b)).all())

    def _want(self, g: np.ndarray, hv: np.ndarray) -> np.ndarray | None:
        side = np.array([-hv[1], hv[0]])
        order = [self.choice] + [i for i in range(len(self.OFFSETS)) if i != self.choice]
        for i in order:
            bk, sd, up = self.OFFSETS[i]
            p = g + np.r_[-hv * bk + side * sd, up]
            if self._valid(p, g):
                self.choice = i
                return p
        return None

    def script(self):
        nd = self.nade
        tt, path = np.asarray(nd["t"]), np.asarray(nd["path"])
        self.fc.enter()
        time.sleep(0.05)
        if self._sync() is None:
            return
        self.ang = (nd["pitch0"], nd["yaw0"])
        t0 = time.monotonic()
        k = 0
        while not self.stop_ev.is_set():
            tau = time.monotonic() - t0
            if tau > nd["until"]:
                break
            q = min(tau, tt[-1])
            g = np.array([np.interp(q, tt, path[:, i]) for i in range(3)])
            lp = self.live_pos() if self.live_pos else None
            if lp is not None:
                g = np.asarray(lp, float)
            nxt = np.array([np.interp(min(q + 0.1, tt[-1]), tt, path[:, i]) for i in range(3)])
            vel = nxt - g
            hv = vel[:2] / (np.linalg.norm(vel[:2]) + 1e-6)
            if k % 3 == 0:
                self._sync()
            k += 1
            want = self._want(g, hv)
            self._look(g + vel * 0.5, smooth=0.6 if tau > 0.12 else 0.35)
            flying = tau < tt[-1] and want is not None
            self.fc.keys(steer_keys(want - self.cam, *self.ang) if flying else set())
            time.sleep(self.dt)


class PullOut(CamScript):
    """From a player's eyes, rise and glide to a verified camera spot while looking at the fight,
    then hold there, slowly following the action (target_fn() -> point or None)."""

    def __init__(self, fc: FreeCam, spot: dict, target_fn=None, hold_s: float = 3.5, max_fly_s: float = 2.5):
        super().__init__(fc)
        self.spot, self.target_fn, self.hold_s, self.max_fly_s = spot, target_fn, hold_s, max_fly_s

    def script(self):
        dest = np.asarray(self.spot["pos"], float)
        look = np.asarray(self.spot["target"], float)
        self.fc.enter()
        time.sleep(0.05)
        if self._sync() is None:
            return
        # phase 1: fly to the spot facing the way we travel (reliable, reads as a camera move)
        self.ang = aim_angles(self.cam, dest)
        t0 = time.monotonic()
        while not self.stop_ev.is_set() and time.monotonic() - t0 < self.max_fly_s:
            self._sync()
            d = dest - self.cam
            if np.linalg.norm(d) < 60:
                break
            self._look(dest, smooth=0.5)
            self.fc.keys({"forward"} if np.linalg.norm(d) > 220 else set())
            time.sleep(self.dt)
        self.fc.release()
        # phase 2: ease round to the fight, then hold and follow it gently
        t1 = time.monotonic()
        while not self.stop_ev.is_set() and time.monotonic() - t1 < self.hold_s:
            tgt = self.target_fn() if self.target_fn else None
            focus = look if tgt is None else 0.7 * look + 0.3 * np.asarray(tgt, float)
            self._look(focus, smooth=0.15)
            time.sleep(self.dt)


class Crane(CamScript):
    """Instant cut into the free camera at the spectated player's view, then a short crane up
    (capped by the ceiling) while tracking a set of players' live positions (focus_fn() ->
    [N,3] chest points or None). No travel to distant spots: the free camera cannot teleport,
    so every free-cam shot starts where a player stands and only makes small, deliberate moves."""

    def __init__(self, fc: FreeCam, focus_fn, rise: float = 150.0, hold_s: float = 5.0, map_name: str | None = None,
                 start_look=None):
        super().__init__(fc)
        self.focus_fn, self.rise, self.hold_s, self.start_look = focus_fn, rise, hold_s, start_look
        from .mapstate import visibility
        self.vc = visibility(map_name) if map_name else None

    def _ceiling(self, p: np.ndarray) -> float:
        if self.vc is None:
            return self.rise
        for h in (self.rise, self.rise * 0.66, self.rise * 0.33, 0.0):
            if self.vc.is_visible(tuple(p), tuple(p + [0, 0, h + 30])):
                return h
        return 0.0

    def script(self):
        self.fc.enter()
        time.sleep(0.03)
        if self._sync() is None:
            return
        start = self.cam.copy()
        rise = self._ceiling(start)
        pts = self.focus_fn()
        focus = np.mean(pts, 0) if pts is not None and len(pts) else self.start_look
        if focus is not None:
            self.ang = aim_angles(self.cam, focus)
            self.fc.look(self.cam, *self.ang)                        # first frame already framed
        t0 = time.monotonic()
        k = 0
        while not self.stop_ev.is_set() and time.monotonic() - t0 < self.hold_s:
            if k % 2 == 0:
                self._sync()
            k += 1
            pts = self.focus_fn()
            if pts is not None and len(pts):
                focus = np.mean(pts, 0)
            if focus is not None:
                self._look(focus, smooth=0.2)
            self.fc.keys({"moveup"} if self.cam[2] - start[2] < rise - 20 else set())
            time.sleep(self.dt)


class TripodFollow(CamScript):
    """Instant cut into the free camera at the thrower's view, small crane up, then pan to keep
    the grenade centred (live_pos() from GSI if available, else the predicted arc), and hold on
    the landing. The camera never travels along the arc, so it never clips through geometry."""

    def __init__(self, fc: FreeCam, nade: dict, live_pos=None, rise: float = 60.0):
        super().__init__(fc)
        self.nade, self.live_pos, self.rise = nade, live_pos, rise

    def script(self):
        nd = self.nade
        tt, path = np.asarray(nd["t"]), np.asarray(nd["path"])
        self.fc.enter()
        time.sleep(0.03)
        if self._sync() is None:
            return
        start = self.cam.copy()
        self.ang = (nd["pitch0"], nd["yaw0"])
        self.fc.look(self.cam, *self.ang)
        t0 = time.monotonic()
        k = 0
        while not self.stop_ev.is_set():
            tau = time.monotonic() - t0
            if tau > nd["until"]:
                break
            q = min(tau + 0.06, tt[-1])
            g = np.array([np.interp(q, tt, path[:, i]) for i in range(3)])
            lp = self.live_pos() if self.live_pos else None
            if lp is not None:
                g = np.asarray(lp, float)
            if k % 3 == 0:
                self._sync()
            k += 1
            self._look(g, smooth=0.55 if tau > 0.1 else 0.3)
            self.fc.keys({"moveup"} if self.cam[2] - start[2] < self.rise - 10 and tau < 0.6 else set())
            time.sleep(self.dt)
