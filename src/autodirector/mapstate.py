"""Map state: what players can see and hear.

GSI gives positions and view directions but no line of sight, sound or map geometry, so we
compute them ourselves - identically for demos (training) and live:

  * line of sight from the map's collision mesh (awpy-data, ~10M rays/s), blocked by active
    smokes (spheres) -> per player a bitmask of the enemy slots they have a clear line to;
  * gunfire: shots fired in the last second (demo: weapon_fire events; live: magazine drops);
  * damage dealt / taken in the last 2 s (demo: player_hurt; live: health drop / round_totaldmg).

Demos need a small event sidecar (<stem>.events.npz, see extract_events) next to the parsed npz.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .constants import MAX_PLAYERS, R

EYE_Z, CHEST_Z = 64.0, 40.0
SMOKE_R = 140.0
SMOKE_LIFE_S = 22.0
SHOT_WIN_S = 1.0
DMG_WIN_S = 2.0
GUNS_EXCLUDE = ("knife", "bayonet", "c4", "grenade", "flashbang", "molotov", "incgrenade", "decoy", "smoke",
                "hegrenade", "taser")


@lru_cache(maxsize=8)
def visibility(map_name: str):
    from awpy import VisibilityChecker
    try:
        return VisibilityChecker(map_name)
    except Exception:
        return None


def _seg_sphere_hit(a: np.ndarray, b: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    """a,b [N,3] segments, c [M,3] sphere centres -> [N] any sphere within r of the segment."""
    if len(c) == 0:
        return np.zeros(len(a), bool)
    ab = b - a
    L2 = np.maximum((ab * ab).sum(-1), 1e-6)
    ac = c[None, :, :] - a[:, None, :]                       # [N,M,3]
    t = np.clip((ac * ab[:, None, :]).sum(-1) / L2[:, None], 0, 1)
    p = a[:, None, :] + t[..., None] * ab[:, None, :]
    return (np.linalg.norm(p - c[None], axis=-1) < r).any(-1)


def vis_masks(map_name: str, raw: np.ndarray, smokes_at: list[np.ndarray] | None = None) -> np.ndarray:
    """raw [T,P,N_RAW] -> [T,P] float bitmask: bit j set if player i (alive) has an unobstructed
    line from eye to enemy j's chest (alive), not through an active smoke."""
    T, P = raw.shape[:2]
    out = np.zeros((T, P), np.float32)
    vc = visibility(map_name)
    if vc is None:
        return out
    alive = raw[:, :, R["alive"]] > 0.5
    team = raw[:, :, R["team_ct"]] > 0.5
    pos = raw[:, :, R["x"]:R["z"] + 1].astype(np.float64)
    ii, jj = np.triu_indices(P, 1)
    ok = alive[:, ii] & alive[:, jj] & (team[:, ii] != team[:, jj])          # [T,pairs]
    tt, pp = np.nonzero(ok)
    if not len(tt):
        return out
    a = pos[tt, ii[pp]] + [0, 0, EYE_Z]
    b = pos[tt, jj[pp]] + [0, 0, CHEST_Z]
    a2 = pos[tt, jj[pp]] + [0, 0, EYE_Z]
    b2 = pos[tt, ii[pp]] + [0, 0, CHEST_Z]
    vis_ij = np.asarray(vc.is_visible_many(a, b))
    vis_ji = np.asarray(vc.is_visible_many(a2, b2))
    if smokes_at is not None:
        for t in np.unique(tt):
            sm = smokes_at[t]
            if len(sm):
                m = tt == t
                vis_ij[m] &= ~_seg_sphere_hit(a[m], b[m], sm, SMOKE_R)
                vis_ji[m] &= ~_seg_sphere_hit(a2[m], b2[m], sm, SMOKE_R)
    bit_j = (2.0 ** jj[pp]).astype(np.float32)
    bit_i = (2.0 ** ii[pp]).astype(np.float32)
    np.add.at(out, (tt[vis_ij], ii[pp][vis_ij]), bit_j[vis_ij])
    np.add.at(out, (tt[vis_ji], jj[pp][vis_ji]), bit_i[vis_ji])
    return out


# ---------------------------------------------------------------------------------------------
# Demo event sidecar
# ---------------------------------------------------------------------------------------------
def clip_drop_window(raw: np.ndarray, wpn: np.ndarray, times: np.ndarray, ep: np.ndarray, win: float) -> np.ndarray:
    """Rounds fired over the last `win` s: magazine drops of the same weapon (reloads refill)."""
    clip = raw[:, :, R["clip"]].astype(np.float64)
    T, P = clip.shape
    drop = np.zeros_like(clip)
    same = np.r_[False, ep[1:] == ep[:-1]][:, None] & np.r_[np.zeros((1, P), bool), wpn[1:] == wpn[:-1]]
    alive = raw[:, :, R["alive"]] > 0.5
    drop[1:] = np.where(same[1:] & alive[1:], np.clip(clip[:-1] - clip[1:], 0, None), 0)
    out = np.zeros((T, P), np.float32)
    starts = np.r_[0, np.where(ep[1:] != ep[:-1])[0] + 1]
    ends = np.r_[starts[1:], T]
    for a, b in zip(starts, ends):
        c = np.vstack([np.zeros((1, P)), np.cumsum(drop[a:b], 0)])
        lo = np.searchsorted(times[a:b], times[a:b] - win, side="right")
        out[a:b] = c[np.arange(1, b - a + 1)] - c[lo]
    return out


def health_drop_window(raw: np.ndarray, times: np.ndarray, ep: np.ndarray, win: float) -> np.ndarray:
    """Health lost (while alive or on the dying frame) over the last `win` seconds, per player.
    Computed from health itself so demos and GSI agree exactly."""
    hp = raw[:, :, R["health"]].astype(np.float64)
    T, P = hp.shape
    drop = np.zeros_like(hp)
    same = np.r_[False, ep[1:] == ep[:-1]]
    drop[1:] = np.where(same[1:, None], np.clip(hp[:-1] - hp[1:], 0, None), 0)
    out = np.zeros((T, P), np.float32)
    starts = np.r_[0, np.where(ep[1:] != ep[:-1])[0] + 1]
    ends = np.r_[starts[1:], T]
    for a, b in zip(starts, ends):
        c = np.cumsum(drop[a:b], 0)
        c = np.vstack([np.zeros((1, P)), c])
        lo = np.searchsorted(times[a:b], times[a:b] - win, side="right")
        out[a:b] = c[np.arange(1, b - a + 1)] - c[lo]
    return out


def sidecar_dir(npz_path: str | Path) -> Path:
    """Sidecars live in <parsed>/mapstate/ so '*.npz' globs over parsed demos never see them."""
    d = Path(npz_path).parent / "mapstate"
    d.mkdir(exist_ok=True)
    return d


def fill_clip_frac(raw: np.ndarray, wpn: np.ndarray) -> None:
    from .constants import CLIP_MAX_ID
    cm = np.asarray(CLIP_MAX_ID, np.float32)[np.asarray(wpn, np.int64)]
    raw[..., R["clip_frac"]] = np.where(cm > 0, np.clip(raw[..., R["clip"]] / np.maximum(cm, 1), 0, 1), 0.0)


def add_map_state(demo) -> None:
    """Fill vis_mask, shots_1s, dmg_taken_2s, dmg_dealt_2s. Line of sight and damage taken need
    only the parsed frames (+ the map mesh); smokes, shots and damage dealt need the event
    sidecar (<parsed>/mapstate/<stem>.events.npz from extract_events)."""
    if not demo.meta.get("_npz"):
        return
    side = sidecar_dir(demo.meta["_npz"]) / f"{demo.name}.events.npz"
    ev = np.load(side) if side.exists() else None
    raw, times, ticks, ep = demo.raw, demo.times, demo.ticks, demo.ep
    tr = demo.meta["tickrate"]
    T = len(times)
    raw[:, :, R["dmg_taken_2s"]] = health_drop_window(raw, times, ep, DMG_WIN_S)
    bomb = sidecar_dir(demo.meta["_npz"]) / f"{demo.name}.bomb.npy"
    if bomb.exists():
        b = np.load(bomb)
        if b.shape[:2] == raw.shape[:2]:
            alive_b = raw[:, :, R["alive"]] > 0.5
            raw[:, :, R["planting"]] = np.where(alive_b, b[:, :, 0], 0)
            raw[:, :, R["defusing"]] = np.where(alive_b, b[:, :, 1], 0)
    ammo = sidecar_dir(demo.meta["_npz"]) / f"{demo.name}.ammo.npy"
    if ammo.exists():
        a = np.load(ammo)
        if a.shape[:2] == raw.shape[:2]:
            alive = raw[:, :, R["alive"]] > 0.5
            raw[:, :, R["clip"]] = np.where(alive, a[:, :, 0], 0)
            raw[:, :, R["reserve"]] = np.where(alive, a[:, :, 1], 0)
            raw[:, :, R["reloading"]] = np.where(alive, a[:, :, 2], 0)
            fill_clip_frac(raw, demo.wpn)
            # gunfire exactly as the live feed sees it: drops of the active gun's magazine
            raw[:, :, R["shots_1s"]] = clip_drop_window(raw, demo.wpn, times, ep, SHOT_WIN_S)
    walk_cache = side.with_name(demo.name + ".walk.npy")
    w0 = R["walk_0"]
    if walk_cache.exists() and np.load(walk_cache, mmap_mode="r").shape == (T, MAX_PLAYERS, MAX_PLAYERS):
        raw[:, :, w0:w0 + MAX_PLAYERS] = np.load(walk_cache).astype(np.float32)
    else:
        from .navdist import walk_dists
        wd = walk_dists(demo.meta["map"], raw)
        np.save(walk_cache, wd.astype(np.float16))
        raw[:, :, w0:w0 + MAX_PLAYERS] = wd
    vis_cache = side.with_name(demo.name + (".vis.npy" if ev is not None else ".vis_nosmoke.npy"))
    if vis_cache.exists() and np.load(vis_cache).shape == (T, MAX_PLAYERS):
        raw[:, :, R["vis_mask"]] = np.load(vis_cache)
    else:
        sm = ev["smokes"] if ev is not None else np.zeros((0, 5))
        smokes_at = None
        if len(sm):
            smokes_at = []
            for t in range(T):
                act = (sm[:, 0] <= ticks[t]) & (ticks[t] < sm[:, 1])
                smokes_at.append(sm[act, 2:5] + [0, 0, 40.0])
        vm = vis_masks(demo.meta["map"], raw, smokes_at)
        np.save(vis_cache, vm)
        raw[:, :, R["vis_mask"]] = vm
    if ev is None:
        return

    def window_counts(rows, slot_col, val=None, win=1.0):
        out = np.zeros((T, MAX_PLAYERS), np.float32)
        if not len(rows):
            return out
        for e in np.unique(rows[:, 1]):
            fi = np.where(ep == e)[0]
            if not len(fi):
                continue
            r = rows[rows[:, 1] == e]
            rt = r[:, 0] / tr
            ft = ticks[fi] / tr
            for s in range(MAX_PLAYERS):
                m = r[:, slot_col] == s
                if not m.any():
                    continue
                st = np.sort(rt[m])
                w = np.ones(m.sum()) if val is None else r[m][np.argsort(rt[m]), val].astype(np.float64)
                cw = np.r_[0, np.cumsum(w)]
                hi = np.searchsorted(st, ft, side="right")
                lo = np.searchsorted(st, ft - win, side="right")
                out[fi, s] = cw[hi] - cw[lo]
        return out

    if not ammo.exists():                       # no magazine data: fall back to weapon_fire events
        raw[:, :, R["shots_1s"]] = window_counts(ev["shots"], 2, None, SHOT_WIN_S)
    hu = ev["hurts"].copy()
    if len(hu):
        hu[:, 4] = np.clip(hu[:, 4], 0, 100)
    hu_a = hu[hu[:, 3] >= 0] if len(hu) else hu
    raw[:, :, R["dmg_dealt_2s"]] = window_counts(hu_a, 3, 4, DMG_WIN_S)


try:                                   # training-data extractors live in a private module
    from .mapstate_build import extract_ammo, extract_bomb, extract_events  # noqa: F401,E402
except ImportError:
    pass
