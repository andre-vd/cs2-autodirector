"""Walking distance between players along the map's navigation mesh (not straight lines through walls).

Per map, once: all-pairs shortest path between nav areas (Floyd-Warshall over the area graph, edge
weight = 3D distance between area centroids), cached at models/maps/<map>.navdist.npz.
Per frame: each alive player's area (nav.find_area, else the nearest area centroid), then
    walk(i, j) = D[a_i, a_j] + |p_i - c_ai| + |p_j - c_aj|     (never less than the straight distance)
Demos (mapstate.add_map_state) and the live feed (gsi.LiveState) both call walk_dists(), so training
and live see identical values. Unknown / dead pairs are -1.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .constants import MAX_PLAYERS, R

CACHE_DIR = Path(__file__).resolve().parents[2] / "models" / "maps"
UNREACHABLE = 8000.0


def _build(map_name: str) -> dict:
    import torch
    from awpy import NavMesh
    nav = NavMesh(map_name)
    a = nav.areas
    ids = a["area_id"].to_numpy().astype(np.int64)
    cen = np.stack([a["centroid_x"].to_numpy(), a["centroid_y"].to_numpy(), a["centroid_z"].to_numpy()], 1)
    idx = {int(k): i for i, k in enumerate(ids)}
    A = len(ids)
    D = torch.full((A, A), float("inf"))
    D.fill_diagonal_(0.0)
    for i, k in enumerate(ids):
        for nb in nav.neighbors(int(k)) or []:
            j = idx.get(int(nb))
            if j is not None:
                w = float(np.linalg.norm(cen[i] - cen[j]))
                D[i, j] = min(float(D[i, j]), w)
    D = torch.minimum(D, D.T)                       # one-way links (drops) count both ways
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = D.to(dev)
    for k in range(A):                              # Floyd-Warshall, one pivot per step
        D = torch.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
    D = torch.nan_to_num(D, posinf=UNREACHABLE).clamp(max=UNREACHABLE).cpu().numpy().astype(np.float16)
    return {"ids": ids, "centroids": cen.astype(np.float32), "dist": D}


@lru_cache(maxsize=4)
def walk_matrix(map_name: str) -> dict:
    """{'ids', 'centroids', 'dist' [A,A] float16, 'nav'} for a map (built and cached on first use)."""
    from awpy import NavMesh
    f = CACHE_DIR / f"{map_name}.navdist.npz"
    if f.exists():
        z = np.load(f)
        res = {k: z[k] for k in ("ids", "centroids", "dist")}
    else:
        res = _build(map_name)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **res)
    res["nav"] = NavMesh(map_name)
    res["index"] = {int(k): i for i, k in enumerate(res["ids"])}
    return res


def area_index(M: dict, pos: np.ndarray) -> np.ndarray:
    """Nav area row for each [N,3] position: the area containing it, else the nearest centroid."""
    out = np.empty(len(pos), np.int64)
    cen = M["centroids"]
    for n, p in enumerate(pos):
        aid = M["nav"].find_area((float(p[0]), float(p[1]), float(p[2])))
        i = M["index"].get(int(aid)) if aid is not None else None
        if i is None:
            d = np.abs(cen[:, :2] - p[:2]).sum(1) + 2.0 * np.abs(cen[:, 2] - p[2])
            i = int(d.argmin())
        out[n] = i
    return out


def walk_dists(map_name: str, raw: np.ndarray) -> np.ndarray:
    """raw [T,P,N_RAW] -> [T,P,P] walking distance between alive players (-1 where unknown)."""
    T, P = raw.shape[:2]
    out = np.full((T, P, P), -1.0, np.float32)
    try:
        M = walk_matrix(map_name)
    except Exception:
        return out
    alive = raw[:, :, R["alive"]] > 0.5
    pos = raw[:, :, R["x"]:R["z"] + 1].astype(np.float32)
    ti, si = np.where(alive)
    if not len(ti):
        return out
    p = pos[ti, si]
    # quantise to 8u so repeated standing positions are looked up once
    q = np.round(p / 8.0).astype(np.int64)
    uq, inv = np.unique(q, axis=0, return_inverse=True)
    ai_u = area_index(M, uq * 8.0)
    ai = np.full((T, P), -1, np.int64)
    ai[ti, si] = ai_u[inv.reshape(-1)]
    off = np.zeros((T, P), np.float32)
    off[ti, si] = np.linalg.norm(p[:, :2] - M["centroids"][ai[ti, si], :2], axis=1)
    D = M["dist"]
    a_safe = np.maximum(ai, 0)
    w = D[a_safe[:, :, None], a_safe[:, None, :]].astype(np.float32) + off[:, :, None] + off[:, None, :]
    straight = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1)
    same = ai[:, :, None] == ai[:, None, :]
    w = np.where(same, straight, np.maximum(w, straight))
    ok = alive[:, :, None] & alive[:, None, :]
    out = np.where(ok, w, -1.0).astype(np.float32)
    idx = np.arange(P)
    out[:, idx, idx] = np.where(alive, 0.0, -1.0)
    return out


WALK_FIELDS = [f"walk_{j}" for j in range(MAX_PLAYERS)]
