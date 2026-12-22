"""Derived per-player features computed from frame history.

This single function is used by BOTH the demo pipeline (vectorised over a whole
round) and the live GSI pipeline (over a short rolling window), which is what
keeps train-time and live inputs identical.
"""

from __future__ import annotations

import numpy as np

from .constants import LOOKBACK_S, R


def forward_from_angles(pitch_deg: np.ndarray, yaw_deg: np.ndarray) -> np.ndarray:
    """Source-engine view angles -> unit forward vector (pitch positive = down)."""
    p = np.radians(pitch_deg)
    y = np.radians(yaw_deg)
    cp = np.cos(p)
    return np.stack([cp * np.cos(y), cp * np.sin(y), -np.sin(p)], axis=-1)


def quantize_like_gsi(raw: np.ndarray) -> np.ndarray:
    """GSI sends positions / forward vectors as text with 2 decimals; match that."""
    for f in ("x", "y", "z", "fx", "fy", "fz"):
        raw[..., R[f]] = np.round(raw[..., R[f]], 2)
    return raw


def add_team_econ(raw: np.ndarray) -> np.ndarray:
    """team_money / team_equip = sum of money / equipment value over the player's team.
    raw: [..., P, N_RAW]; empty slots are all-zero so they don't count."""
    ct = raw[..., R["team_ct"]] > 0.5
    for src, dst in (("money", "team_money"), ("equip", "team_equip")):
        v = raw[..., R[src]]
        s_ct = (v * ct).sum(-1, keepdims=True)
        s_t = (v * ~ct).sum(-1, keepdims=True)
        raw[..., R[dst]] = np.where(ct, s_ct, s_t)
    return raw


def add_derived(times: np.ndarray, raw: np.ndarray, lookback: float = LOOKBACK_S) -> np.ndarray:
    """Fill vx, vy, vz, ang_speed in-place-ish (returns raw).

    times: [T] seconds, strictly increasing.  raw: [T, P, N_RAW].
    For frame t we compare against the most recent frame at or before
    times[t] - lookback (or the first frame).  Players that were dead at either
    end get zeros.
    """
    T = len(times)
    if T == 0:
        return raw
    target = times - lookback
    j = np.searchsorted(times, target, side="right") - 1
    j = np.clip(j, 0, T - 1)
    dt = times - times[j]
    valid_t = dt > 1e-6
    dt_safe = np.where(valid_t, dt, 1.0)[:, None]

    pos = raw[:, :, [R["x"], R["y"], R["z"]]]
    fwd = raw[:, :, [R["fx"], R["fy"], R["fz"]]]
    alive_now = raw[:, :, R["alive"]] > 0.5
    alive_then = raw[j, :, R["alive"]] > 0.5
    ok = alive_now & alive_then & valid_t[:, None]

    vel = (pos - pos[j]) / dt_safe[:, :, None]
    # teleports (round restarts, spawn) -> clamp absurd values
    vel = np.clip(vel, -600.0, 600.0)
    cos = np.clip(np.sum(fwd * fwd[j], axis=-1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos)) / dt_safe
    ang = np.clip(ang, 0.0, 2000.0)

    raw[:, :, R["vx"]] = np.where(ok, vel[..., 0], 0.0)
    raw[:, :, R["vy"]] = np.where(ok, vel[..., 1], 0.0)
    raw[:, :, R["vz"]] = np.where(ok, vel[..., 2], 0.0)
    raw[:, :, R["ang_speed"]] = np.where(ok, ang, 0.0)
    return raw
