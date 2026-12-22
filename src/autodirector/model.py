"""Feature construction (torch) + the director network.

Network = set transformer over 10 player tokens + 1 global token.
  * player token  = MLP(self + aggregated-relational features)
                  + weapon / weapon-class embeddings
                  + map-conditioned position encoding (Fourier(xyz) ++ map_emb)
                  + hashed (map, cell) embeddings at fine and coarse scale
                    -> the model can memorise map-specific spots (angles,
                       chokes, common duel positions) per map
  * attention bias = MLP(pairwise features): distance, height delta,
                     crosshair angle i->j and j->i, enemy flag, closing speed
  * heads: W(s, a)  - RL value of having the camera on player a
           aux      - P(kill within h), P(death within h) for each horizon
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import (
    AUX_HORIZONS_S, G, MAPS, N_GLOB, R, WEAPON_CLASS_ID, WEAPON_CLASSES, WEAPONS,
)

EYE_Z = 64.0
BODY_Z = 48.0
N_PAIR = 9
N_SELF = 27
N_GLOBF = 12


def _angle_deg(cos: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6)))


N_SELF_V2 = 6   # feat_version 2: team economy + match K/D
N_SELF_V3 = 9   # feat_version 3: map state (line of sight, gunfire, damage, audible movement)
N_PAIR_V3 = 4   # feat_version 3: i->j / j->i clear line of sight, and the same inside the viewer's FOV
N_SELF_V6 = 4   # feat_version 6: walking distance to nearest enemy, enemies within 1000u on foot, detour, ETA
N_PAIR_V6 = 2   # feat_version 6: walking distance i<->j, and how much longer it is than the straight line
N_SELF_V5 = 4   # feat_version 5: planting / defusing (+ with enemies alive, + while seen)
N_SELF_V4 = 6   # feat_version 4: magazine, reserve, reloading (+ exposed while reloading, enemies reloading)
FOV_DEG = 45.0


def build_features(raw: torch.Tensor, glob: torch.Tensor, feat_version: int = 1):
    """raw [B,P,R], glob [B,G] -> self [B,P,N_SELF], pair [B,P,P,N_PAIR], g [B,N_GLOBF], alive [B,P] bool."""
    alive = raw[..., R["alive"]] > 0.5
    team = raw[..., R["team_ct"]]
    pos = raw[..., R["x"]:R["z"] + 1]
    fwd = raw[..., R["fx"]:R["fz"] + 1]
    vel = raw[..., R["vx"]:R["vz"] + 1]

    eye = pos + pos.new_tensor([0.0, 0.0, EYE_Z])
    body = pos + pos.new_tensor([0.0, 0.0, BODY_Z])
    d = body[:, None, :, :] - eye[:, :, None, :]                 # i's eye -> j's body
    dist = d.norm(dim=-1).clamp_min(1.0)                          # [B,P,P]
    u = d / dist[..., None]
    ang_ij = _angle_deg((fwd[:, :, None, :] * u).sum(-1))         # i's crosshair off j
    ang_ji = ang_ij.transpose(1, 2)                               # j's crosshair off i
    enemy = (team[:, :, None] != team[:, None, :]).float()
    both = (alive[:, :, None] & alive[:, None, :]).float()
    eye_mask = torch.eye(raw.shape[1], device=raw.device, dtype=torch.bool)[None]
    both = both.masked_fill(eye_mask, 0.0)
    closing = ((vel[:, None, :, :] - vel[:, :, None, :]) * u).sum(-1)  # <0 = approaching
    dz = d[..., 2]

    ld = torch.log1p(dist / 100.0) / 4.0
    pair = torch.stack([
        ld, dz / 512.0, ang_ij / 180.0, ang_ji / 180.0, enemy, both,
        closing / 250.0,
        ((ang_ij < 10) & (dist < 3500)).float(), ((ang_ji < 10) & (dist < 3500)).float(),
    ], dim=-1) * both[..., None]
    if feat_version >= 3:
        P_ = raw.shape[1]
        mask = raw[..., R["vis_mask"]].long()                                   # [B,P]
        bits = torch.arange(P_, device=raw.device)
        vis_ij = ((mask[:, :, None] >> bits[None, None, :]) & 1).float() * both  # i has a clear line to j
        vis_ji = vis_ij.transpose(1, 2)
        sees_ij = vis_ij * (ang_ij < FOV_DEG).float()
        sees_ji = vis_ji * (ang_ji < FOV_DEG).float()
        pair = torch.cat([pair, torch.stack([vis_ij, vis_ji, sees_ij, sees_ji], -1)], -1)
    if feat_version >= 6:
        w0 = R["walk_0"]
        walk = raw[..., w0:w0 + raw.shape[1]]                                     # [B,P,P] nav-mesh distance
        wok = (walk >= 0).float() * both
        detour = ((walk / dist.clamp(min=50.0)).clamp(1.0, 4.0) - 1.0) / 3.0       # 0 = open, 1 = 4x around walls
        pair = torch.cat([pair, torch.stack([torch.log1p(walk.clamp(min=0) / 100.0) / 4.0 * wok,
                                             detour * wok], -1)], -1)

    # aggregate over alive enemies / teammates
    em = (enemy * both) > 0.5
    tm = ((1 - enemy) * both) > 0.5
    BIG = 1e4
    near_e = torch.where(em, dist, torch.full_like(dist, BIG)).amin(-1)
    near_t = torch.where(tm, dist, torch.full_like(dist, BIG)).amin(-1)
    min_ang_me = torch.where(em, ang_ij, torch.full_like(dist, 180.0)).amin(-1)
    min_ang_them = torch.where(em, ang_ji, torch.full_like(dist, 180.0)).amin(-1)
    facing = (em & (ang_ij < 30) & (dist < 3000)).float().sum(-1) / 5.0
    aimed_at = (em & (ang_ji < 15) & (dist < 3000)).float().sum(-1) / 5.0
    close_e = (em & (dist < 1200)).float().sum(-1) / 5.0
    mutual = (em & (ang_ij < 15) & (ang_ji < 15) & (dist < 3000)).any(-1).float()
    n_alive_team = ((tm.float().sum(-1) + 1) * alive.float()) / 5.0
    n_alive_enemy = (enemy * alive[:, None, :].float()).sum(-1) / 5.0

    bomb = glob[:, G["bomb_x"]:G["bomb_z"] + 1]
    bk = glob[:, G["bomb_known"]][:, None]
    bdist = (pos - bomb[:, None, :]).norm(dim=-1)

    speed = vel[..., :2].norm(dim=-1)
    self_f = torch.stack([
        alive.float(), team,
        pos[..., 0] / 2048.0, pos[..., 1] / 2048.0, pos[..., 2] / 512.0,
        fwd[..., 0], fwd[..., 1], fwd[..., 2],
        raw[..., R["health"]] / 100.0, raw[..., R["armor"]] / 100.0,
        raw[..., R["helmet"]], raw[..., R["defuser"]], raw[..., R["flashed"]],
        raw[..., R["has_bomb"]], raw[..., R["money"]] / 16000.0, raw[..., R["equip"]] / 6000.0,
        vel[..., 0] / 250.0, vel[..., 1] / 250.0, vel[..., 2] / 250.0, speed / 250.0,
        torch.log1p(raw[..., R["ang_speed"]]) / 7.0,
        torch.log1p(near_e.clamp(max=BIG) / 100.0) / 5.0,
        torch.log1p(near_t.clamp(max=BIG) / 100.0) / 5.0,
        min_ang_me / 180.0, min_ang_them / 180.0,
        mutual,  # an enemy and I are aiming at each other: imminent duel
        torch.log1p(bdist / 100.0) / 5.0 * bk,
    ], dim=-1)
    self_f = torch.cat([self_f, torch.stack([facing, aimed_at, close_e, n_alive_team, n_alive_enemy], -1)], -1)
    if feat_version >= 3:
        em_f = em.float()
        shots = raw[..., R["shots_1s"]]
        near_e_shots = (em_f * (dist < 2000).float() * shots[:, None, :]).sum(-1)    # enemy gunfire nearby
        loud = (vel[..., :2].norm(dim=-1) > 150).float()
        audible = loud * (em_f * (dist < 1100).float()).amax(-1)                      # enemies can hear my steps
        v3 = torch.stack([
            (vis_ij * em_f).sum(-1) / 5.0, (sees_ij * em_f).sum(-1) / 5.0, (sees_ji * em_f).sum(-1) / 5.0,
            (vis_ij * em_f).amax(-1), torch.log1p(shots) / 2.5, torch.log1p(near_e_shots) / 3.0,
            raw[..., R["dmg_taken_2s"]] / 100.0, raw[..., R["dmg_dealt_2s"]].clamp(max=300) / 100.0, audible,
        ], -1)
    if feat_version >= 4:
        rel = raw[..., R["reloading"]]
        cf = raw[..., R["clip_frac"]]
        v4 = torch.stack([
            cf, (cf < 0.25).float() * (raw[..., R["clip_frac"]] >= 0).float(),
            torch.log1p(raw[..., R["reserve"]]) / 5.0, rel,
            rel * ((sees_ji * em_f).sum(-1) > 0).float(),                       # reloading while an enemy sees me
            (vis_ij * em_f * rel[:, None, :]).sum(-1) / 5.0,                    # visible enemies reloading
        ], -1)
    if feat_version >= 5:
        pl, de = raw[..., R["planting"]], raw[..., R["defusing"]]
        enemies_left = (enemy * alive[:, None, :].float()).sum(-1)
        seen = ((sees_ji * em_f).sum(-1) > 0).float()
        v5 = torch.stack([pl, de, de * (enemies_left > 0).float(), (pl + de).clamp(max=1) * seen], -1)
    if feat_version >= 6:
        ew = em & (walk >= 0)
        we = torch.where(ew, walk, torch.full_like(walk, BIG))
        near_we, arg = we.min(-1)
        has = (near_we < BIG).float()
        det_near = detour.gather(-1, arg[..., None]).squeeze(-1) * has
        # seconds until contact if both run at each other (+100 u/s so standing players still count)
        eta = we / (speed[:, :, None] + speed[:, None, :] + 100.0)
        eta = torch.where(ew, eta, torch.full_like(eta, 60.0)).amin(-1).clamp(max=60.0)
        v6 = torch.stack([torch.log1p(near_we.clamp(max=BIG) / 100.0) / 5.0,
                          (ew & (walk < 1000)).float().sum(-1) / 5.0, det_near,
                          torch.log1p(eta) / 4.2], -1)
    if feat_version >= 2:
        k, dth = raw[..., R["kills"]], raw[..., R["deaths"]]
        ct = team > 0.5
        te = raw[..., R["team_equip"]]
        ct_e = torch.where(ct, te, torch.zeros_like(te)).amax(-1, keepdim=True)
        t_e = torch.where(~ct, te, torch.zeros_like(te)).amax(-1, keepdim=True)
        enemy_e = torch.where(ct, t_e, ct_e)
        self_f = torch.cat([self_f, torch.stack([
            raw[..., R["team_money"]] / 40000.0, te / 30000.0,
            (te - enemy_e) / 30000.0,                                   # equipment advantage
            torch.log1p(k) / 3.5, torch.log1p(dth) / 3.5,
            (k / dth.clamp_min(1.0)).clamp(max=4.0) / 2.0,              # K/D ratio
        ], -1)], -1)
    if feat_version >= 3:
        self_f = torch.cat([self_f, v3], -1)
    if feat_version >= 4:
        self_f = torch.cat([self_f, v4], -1)
    if feat_version >= 5:
        self_f = torch.cat([self_f, v5], -1)
    if feat_version >= 6:
        self_f = torch.cat([self_f, v6], -1)
    self_f = self_f * alive[..., None].float()

    t_alive = (alive & (team < 0.5)).float().sum(-1) / 5.0
    ct_alive = (alive & (team > 0.5)).float().sum(-1) / 5.0
    g = torch.stack([
        glob[:, G["phase_live"]], glob[:, G["phase_bomb"]], glob[:, G["phase_over"]],
        glob[:, G["phase_remaining"]] / 115.0, t_alive, ct_alive,
        bomb[:, 0] / 2048.0 * bk[:, 0], bomb[:, 1] / 2048.0 * bk[:, 0], bomb[:, 2] / 512.0 * bk[:, 0],
        bk[:, 0], t_alive - ct_alive, (t_alive + ct_alive),
    ], dim=-1)
    return self_f, pair, g, alive


N_SELF_TOTAL = N_SELF + 5


def n_self(feat_version: int) -> int:
    return (N_SELF_TOTAL + (N_SELF_V2 if feat_version >= 2 else 0) + (N_SELF_V3 if feat_version >= 3 else 0)
            + (N_SELF_V4 if feat_version >= 4 else 0) + (N_SELF_V5 if feat_version >= 5 else 0)
            + (N_SELF_V6 if feat_version >= 6 else 0))


def n_pair(feat_version: int) -> int:
    return N_PAIR + (N_PAIR_V3 if feat_version >= 3 else 0) + (N_PAIR_V6 if feat_version >= 6 else 0)


def cell_hash(map_id: torch.Tensor, pos: torch.Tensor, size_xy: float, size_z: float, n: int) -> torch.Tensor:
    c = torch.floor(pos / pos.new_tensor([size_xy, size_xy, size_z])).long()
    h = (map_id[:, None] * 1000003) ^ (c[..., 0] * 73856093) ^ (c[..., 1] * 19349663) ^ (c[..., 2] * 83492791)
    return torch.remainder(h, n)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias):  # x [B,N,d], bias [B,H,N,N]
        B, N, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias.to(q.dtype))
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.ln2(x)))


class DirectorNet(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4, n_cells: int = 1 << 15,
                 n_freq: int = 12, dropout: float = 0.1, cell_drop: float = 0.0,
                 hist_len: int = 0, hist_stride_s: float = 0.25, hist_offsets: list[float] | None = None,
                 feat_version: int = 1, temporal: bool = False, t_dim: int = 64, t_layers: int = 2):
        super().__init__()
        # temporal window: snapshots at these many seconds before now (legacy: hist_len x stride)
        if hist_offsets is None:
            hist_offsets = [(k + 1) * hist_stride_s for k in range(hist_len)]
        hist_offsets = [float(o) for o in hist_offsets]
        hist_len = len(hist_offsets)
        self.config = dict(d=d, layers=layers, heads=heads, n_cells=n_cells, n_freq=n_freq,
                           dropout=dropout, cell_drop=cell_drop, hist_len=hist_len,
                           hist_stride_s=hist_stride_s, hist_offsets=hist_offsets, feat_version=feat_version,
                           temporal=temporal, t_dim=t_dim, t_layers=t_layers)
        self.temporal = bool(temporal) and hist_len > 0
        self.feat_version = feat_version
        ns = n_self(feat_version)
        self.cell_drop = cell_drop
        self.hist_len, self.hist_stride_s, self.hist_offsets = hist_len, hist_stride_s, hist_offsets
        if hist_len > 0 and temporal:
            # per-player time encoder: "now" + each past snapshot (as change since then) are tokens,
            # with a learned embedding per time offset; attention over time, read out at "now"
            self.t_now = nn.Linear(ns, t_dim)
            self.t_hist = nn.Linear(ns, t_dim)
            self.t_pos = nn.Parameter(torch.zeros(hist_len + 1, t_dim))
            nn.init.normal_(self.t_pos, std=0.02)
            self.t_blocks = nn.ModuleList(Block(t_dim, 4, dropout) for _ in range(t_layers))
            self.t_out = nn.Sequential(nn.LayerNorm(t_dim), nn.Linear(t_dim, d))
            self.hist_glob = nn.Sequential(nn.Linear(hist_len * N_GLOBF, d), nn.GELU(), nn.Linear(d, d))
        elif hist_len > 0:
            self.hist_player = nn.Sequential(nn.Linear(hist_len * ns, 2 * d), nn.GELU(),
                                             nn.Linear(2 * d, d))
            self.hist_glob = nn.Sequential(nn.Linear(hist_len * N_GLOBF, d), nn.GELU(), nn.Linear(d, d))
        self.layers_n, self.heads = layers, heads
        self.n_cells = n_cells
        self.self_in = nn.Sequential(nn.Linear(ns, d), nn.GELU(), nn.Linear(d, d))
        self.wpn_emb = nn.Embedding(len(WEAPONS), d)
        self.wcls_emb = nn.Embedding(len(WEAPON_CLASSES), d)
        self.register_buffer("wcls_of", torch.tensor(WEAPON_CLASS_ID, dtype=torch.long), persistent=False)
        self.team_emb = nn.Embedding(2, d)
        self.map_emb = nn.Embedding(len(MAPS), d)
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.pos_mlp = nn.Sequential(nn.Linear(3 * 2 * n_freq + d, d), nn.GELU(), nn.Linear(d, d))
        self.cell_fine = nn.Embedding(n_cells, d)
        self.cell_coarse = nn.Embedding(n_cells, d)
        nn.init.normal_(self.cell_fine.weight, std=0.01)
        nn.init.normal_(self.cell_coarse.weight, std=0.01)
        self.glob_in = nn.Sequential(nn.Linear(N_GLOBF, d), nn.GELU(), nn.Linear(d, d))
        self.pair_mlp = nn.Sequential(nn.Linear(n_pair(feat_version), 64), nn.GELU(), nn.Linear(64, heads * layers))
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d)
        self.q_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.aux_head = nn.Linear(d, 2 * len(AUX_HORIZONS_S))
        # aleatoric head: log-variance of the return around W (irreducible noise of the state)
        self.q_logvar = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.has_logvar = True

    def forward(self, raw, wpn, glob, map_id, hist_raw=None, hist_glob=None, return_logvar: bool = False):
        """hist_raw [B,H,P,R] / hist_glob [B,H,G]: snapshots at t - hist_offsets[k]."""
        B, P, _ = raw.shape
        self_f, pair, g, alive = build_features(raw, glob, self.feat_version)
        pos = raw[..., R["x"]:R["z"] + 1]
        m = self.map_emb(map_id)                                         # [B,d]
        pn = pos / 4096.0
        four = (pn[..., None] * self.freqs).flatten(-2)                  # [B,P,3F]
        four = torch.cat([four.sin(), four.cos(), m[:, None, :].expand(B, P, -1)], -1)
        wpn = wpn.long()
        cells = (self.cell_fine(cell_hash(map_id, pos, 160.0, 128.0, self.n_cells))
                 + self.cell_coarse(cell_hash(map_id, pos, 640.0, 256.0, self.n_cells)))
        if self.training and self.cell_drop > 0:
            keep = (torch.rand(B, P, 1, device=raw.device) > self.cell_drop).to(cells.dtype)
            cells = cells * keep
        tok = (self.self_in(self_f) + self.wpn_emb(wpn) + self.wcls_emb(self.wcls_of[wpn])
               + self.team_emb(raw[..., R["team_ct"]].long().clamp(0, 1))
               + self.pos_mlp(four) + cells)
        gt = self.glob_in(g) + m
        if self.hist_len > 0:
            H = self.hist_len
            hs, _, hg, _ = build_features(hist_raw.reshape(B * H, P, -1), hist_glob.reshape(B * H, -1), self.feat_version)
            # express history relative to now so "what changed" is explicit
            hs = hs.view(B, H, P, -1) - self_f[:, None]
            hg = hg.view(B, H, -1) - g[:, None]
            if self.temporal:
                seq = torch.cat([self.t_now(self_f)[:, None], self.t_hist(hs)], 1)      # [B,1+H,P,t]
                seq = seq.permute(0, 2, 1, 3).reshape(B * P, H + 1, -1) + self.t_pos
                for blk in self.t_blocks:
                    seq = blk(seq, None)
                tok = tok + self.t_out(seq[:, 0]).view(B, P, -1)
            else:
                tok = tok + self.hist_player(hs.permute(0, 2, 1, 3).reshape(B, P, -1))
            gt = gt + self.hist_glob(hg.reshape(B, -1))
        tok = tok * alive[..., None].float()
        x = torch.cat([gt[:, None, :], tok], 1)                          # [B,1+P,d]

        pb = self.pair_mlp(pair).permute(0, 3, 1, 2)                     # [B,L*H,P,P]
        bias = x.new_zeros(B, self.layers_n * self.heads, P + 1, P + 1)
        bias[:, :, 1:, 1:] = pb
        key_ok = torch.cat([alive.new_ones(B, 1), alive], 1)             # dead players are not keys
        bias = bias.masked_fill(~key_ok[:, None, None, :], float("-inf"))
        for li, blk in enumerate(self.blocks):
            x = blk(x, bias[:, li * self.heads:(li + 1) * self.heads])
        h = self.ln_f(x[:, 1:])
        W = self.q_head(h).squeeze(-1)
        aux = self.aux_head(h)
        if return_logvar:
            return W, aux, alive, self.q_logvar(h).squeeze(-1).clamp(-10.0, 6.0)
        return W, aux, alive


@torch.no_grad()
def mc_uncertainty(net: DirectorNet, inputs: tuple, T: int = 8) -> dict[str, torch.Tensor]:
    """Split predictive uncertainty into aleatoric (data noise) and epistemic (model doubt).

    Epistemic = disagreement between T stochastic passes with dropout/cell-dropout on
    (MC dropout). Aleatoric = what the model says is irreducible even if it were certain.
      Q:   aleatoric sigma = sqrt(mean exp(logvar)),  epistemic sigma = std of W over passes
      aux: aleatoric = mean binary entropy of p,      epistemic = mutual information (BALD)
    All returned as [B,P] (aux averaged over its 8 outputs), in nats / reward units."""
    was = net.training
    net.train()
    Ws, Ps, LV = [], [], []
    for _ in range(T):
        W, aux, _, lv = net(*inputs, return_logvar=True)
        Ws.append(W.float())
        Ps.append(torch.sigmoid(aux.float()).clamp(1e-6, 1 - 1e-6))
        LV.append(lv.float())
    net.train(was)
    W, P, LV = torch.stack(Ws), torch.stack(Ps), torch.stack(LV)
    ent = lambda p: -(p * p.log() + (1 - p) * (1 - p).log())
    pm = P.mean(0)
    exp_ent = ent(P).mean(0)
    out = {"q_epi": W.std(0), "aux_ale": exp_ent.mean(-1), "aux_epi": (ent(pm) - exp_ent).mean(-1)}
    out["q_ale"] = LV.exp().mean(0).sqrt() if getattr(net, "has_logvar", False) else torch.zeros_like(out["q_epi"])
    return out


def load_checkpoint(path, device: str = "cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = DirectorNet(**ck["net_config"]).to(device)
    missing, unexpected = net.load_state_dict(ck["state"], strict=False)
    bad = [k for k in missing if not k.startswith("q_logvar.")] + list(unexpected)
    if bad:
        raise RuntimeError(f"checkpoint {path} does not match the model: {bad[:5]}")
    net.has_logvar = not any(k.startswith("q_logvar.") for k in missing)  # older checkpoints lack it
    net.eval()
    return net, ck
