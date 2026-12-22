"""Grenade lineups and our own throw-trajectory model.

The camera pan that follows a thrown grenade needs to know where the grenade is. CS2 can
report it (GSI allgrenades), but we predict it ourselves from the thrower's state at release,
so the shot works with no extra game data. The model is the Source throw rule:

    pitch' = pitch - (90 - |pitch|) * lift / 90          (grenades leave slightly above aim)
    v0     = forward(pitch', yaw) * speed + player_velocity * vel_mult
    p(t)   = eye + forward * 16 + v0 t - 1/2 g t^2  (z)

Parameters are fitted to real projectile paths from demos (scripts/fit_nade_physics.py ->
models/nade_physics.json). Bounces are not modelled (no map geometry), so the pan follows the
arc and then holds where the arc meets the thrower's floor height or the fitted flight time.
"""

from __future__ import annotations

import json
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np

EYE_STAND, EYE_DUCK = 64.0, 46.0


@dataclass
class NadeParams:
    speed: float = 675.0
    gravity: float = 320.0      # sv_gravity 800 x grenade gravity scale 0.4
    lift: float = 10.0
    vel_mult: float = 1.25
    src_fwd: float = 16.0

    def as_tuple(self):
        return astuple(self)


def load_params(path: str | Path = "models/nade_physics.json") -> tuple[NadeParams, dict]:
    p = Path(path)
    if not p.exists():
        return NadeParams(), {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return NadeParams(**d["params"]), d.get("flight_s", {})


def _fwd(pitch_deg, yaw_deg):
    p, y = np.radians(pitch_deg), np.radians(yaw_deg)
    return np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])


def predict(pos, pitch, yaw, vel, t, prm: NadeParams | None = None, duck: float = 0.0) -> np.ndarray:
    """pos: feet position at release, pitch/yaw in Source degrees (pitch + = down), vel: player
    velocity. Returns [len(t), 3] predicted projectile positions t seconds after release."""
    prm = prm or NadeParams()
    if pitch > 90:
        pitch -= 360
    pitch2 = pitch - (90 - abs(pitch)) * prm.lift / 90.0
    f = _fwd(pitch2, yaw)
    eye = np.asarray(pos, np.float64) + [0, 0, EYE_STAND - (EYE_STAND - EYE_DUCK) * duck]
    src = eye + _fwd(pitch2, yaw) * prm.src_fwd
    v0 = f * prm.speed + np.asarray(vel, np.float64) * prm.vel_mult
    t = np.asarray(t, np.float64)[:, None]
    out = src + v0 * t
    out[:, 2] -= 0.5 * prm.gravity * t[:, 0] ** 2
    return out


def flight_path(pos, pitch, yaw, vel, prm: NadeParams | None = None, max_s: float = 2.0,
                floor_z: float | None = None, dt: float = 1 / 32, duck: float = 0.0):
    """Predicted path until it falls back to floor_z (the thrower's feet by default) or max_s."""
    t = np.arange(0.0, max_s + 1e-9, dt)
    path = predict(pos, pitch, yaw, vel, t, prm, duck)
    floor = (pos[2] if floor_z is None else floor_z) + 8.0
    apex = int(np.argmax(path[:, 2]))
    below = np.where(path[apex:, 2] < floor)[0]
    end = apex + int(below[0]) + 1 if len(below) else len(t)
    return t[:end], path[:end]


def aim_angles(cam: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Source (pitch, yaw) for a camera at cam looking at target."""
    d = np.asarray(target, np.float64) - np.asarray(cam, np.float64)
    yaw = float(np.degrees(np.arctan2(d[1], d[0])))
    pitch = float(np.degrees(np.arctan2(-d[2], np.hypot(d[0], d[1]))))
    return pitch, yaw


def nade_kind(weapon: str) -> str | None:
    w = str(weapon)
    for key, kind in (("smoke", "smoke"), ("molotov", "molotov"), ("incgren", "molotov"), ("flash", "flash"),
                      ("hegren", "he"), ("decoy", "decoy")):
        if key in w:
            return kind
    return None


class LineupTracker:
    """Who is lining up a grenade: holding one, (almost) stationary, aim steady, for how long."""

    def __init__(self, max_speed: float = 30.0, max_ang_speed: float = 40.0):
        self.max_speed, self.max_ang = max_speed, max_ang_speed
        self.since: dict[str, float] = {}

    def update(self, t: float, keys, holding_nade: np.ndarray, speed: np.ndarray, ang_speed: np.ndarray,
               alive: np.ndarray) -> dict[str, float]:
        """Returns {key: seconds lining up} for everyone currently lining up."""
        out = {}
        for i, k in enumerate(keys):
            if k and alive[i] and holding_nade[i] and speed[i] < self.max_speed and ang_speed[i] < self.max_ang:
                self.since.setdefault(k, t)
                out[k] = t - self.since[k]
            else:
                self.since.pop(k, None)
        return out
