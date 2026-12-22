"""Shared vocabularies and the canonical raw-frame schema.

Both data sources (demo files via demoparser2, live games via CS2 Game State
Integration) are converted into the SAME raw frame layout defined here, so the
model sees identical inputs in training and live.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------
# Frame schema
# --------------------------------------------------------------------------
MAX_PLAYERS = 10
SAMPLE_HZ = 8  # frames per second used for training / simulation
LOOKBACK_S = 0.25  # window used for derived velocity / view rotation speed


def as_offsets(offsets, stride_s: float | None = None) -> list[float]:
    """Accept an explicit offsets list, or the legacy (hist_len, stride) form."""
    if isinstance(offsets, int) or type(offsets).__name__.startswith(("int", "uint")):
        return [(k + 1) * (stride_s or 0.25) for k in range(int(offsets))]
    return [float(o) for o in (offsets or [])]


def context_offsets(context_s: float) -> list[float]:
    """Seconds into the past the model sees, dense near 'now' and sparser further back:
    every 0.25 s up to 2 s, every 0.5 s up to 4 s, then every 1 s up to context_s.
    8 s -> 16 snapshots. All multiples of the 1/8 s sample period."""
    out, t = [], 0.0
    while True:
        t += 0.25 if t < 2.0 else 0.5 if t < 4.0 else 1.0
        if t > context_s + 1e-9:
            return out
        out.append(round(t, 3))

# Per-player raw fields. vx..ang_speed are *derived* from frame history by
# frames.add_derived(); team_money..deaths are match context filled by
# frames.add_team_econ() + the K/D source (demo kill list / GSI match_stats).
# Append only: old checkpoints index fields by name and ignore extra columns.
RAW_FIELDS = [
    "alive", "team_ct",
    "x", "y", "z",
    "fx", "fy", "fz",          # unit view (crosshair) direction
    "health", "armor", "helmet", "defuser",
    "flashed",                 # 0..1
    "has_bomb",
    "money", "equip",
    "vx", "vy", "vz", "ang_speed",  # derived
    "team_money", "team_equip",     # sum over the player's team (all players, alive or not)
    "kills", "deaths",              # match totals so far (feat_version >= 2)
    "vis_mask",                     # bitmask of enemy slots in clear line of sight (mapstate, v3)
    "shots_1s",                     # gunshots fired in the last second
    "dmg_taken_2s", "dmg_dealt_2s", # health damage in the last 2 s
    "clip", "clip_frac",            # rounds in the magazine, and as a share of a full one (v4)
    "reserve", "reloading",         # reserve rounds; 1 while reloading
    "planting", "defusing",         # 1 while arming / defusing the C4 (v5)
    # walking distance (nav mesh) from this player to player slot j, -1 if unknown / dead (v6, navdist.py)
    "walk_0", "walk_1", "walk_2", "walk_3", "walk_4", "walk_5", "walk_6", "walk_7", "walk_8", "walk_9",
]
R = {name: i for i, name in enumerate(RAW_FIELDS)}
N_RAW = len(RAW_FIELDS)
DERIVED = ["vx", "vy", "vz", "ang_speed"]

GLOB_FIELDS = [
    "phase_live", "phase_bomb", "phase_over",
    "phase_remaining",         # seconds left in current phase
    "bomb_x", "bomb_y", "bomb_z", "bomb_known",
]
G = {name: i for i, name in enumerate(GLOB_FIELDS)}
N_GLOB = len(GLOB_FIELDS)

ROUND_TIME_S = 115.0
BOMB_TIME_S = 40.0

# --------------------------------------------------------------------------
# Maps. Index 0 = unknown map (still works: positions fall back to the
# map-agnostic encoders).  Append only — never reorder (breaks checkpoints).
# --------------------------------------------------------------------------
MAPS = [
    "<unk>",
    "de_mirage", "de_inferno", "de_nuke", "de_ancient", "de_anubis",
    "de_dust2", "de_vertigo", "de_overpass", "de_train", "de_cache",
    "de_italy", "cs_office", "de_basalt", "de_edin", "de_palais",
    "de_whistle", "de_jura", "de_grail", "de_thera", "de_mills",
    "de_assembly", "de_memento", "de_brewery", "de_dogtown",
]
MAP_ID = {m: i for i, m in enumerate(MAPS)}


def map_id(name: str | None) -> int:
    if not name:
        return 0
    name = name.lower().strip()
    # workshop paths like "workshop/123/de_mirage"
    name = name.rsplit("/", 1)[-1]
    return MAP_ID.get(name, 0)


# --------------------------------------------------------------------------
# Weapons: (canonical, class, normalized aliases).  Aliases cover both demo
# display names ("M4A1-S") and GSI names ("weapon_m4a1_silencer").
# --------------------------------------------------------------------------
WEAPON_CLASSES = ["none", "other", "knife", "pistol", "smg", "rifle", "sniper",
                  "shotgun", "mg", "grenade", "c4", "taser"]
_W = [
    ("ak47", "rifle", ["ak47"]),
    ("m4a4", "rifle", ["m4a4", "m4a1"]),  # GSI weapon_m4a1 == M4A4
    ("m4a1s", "rifle", ["m4a1s", "m4a1silencer"]),
    ("famas", "rifle", ["famas"]),
    ("galil", "rifle", ["galilar", "galil"]),
    ("aug", "rifle", ["aug"]),
    ("sg553", "rifle", ["sg553", "sg556"]),
    ("awp", "sniper", ["awp"]),
    ("ssg08", "sniper", ["ssg08"]),
    ("scar20", "sniper", ["scar20"]),
    ("g3sg1", "sniper", ["g3sg1"]),
    ("glock", "pistol", ["glock18", "glock"]),
    ("usp", "pistol", ["usps", "uspsilencer"]),
    ("p2000", "pistol", ["p2000", "hkp2000"]),
    ("p250", "pistol", ["p250"]),
    ("deagle", "pistol", ["deserteagle", "deagle"]),
    ("r8", "pistol", ["r8revolver", "revolver"]),
    ("fiveseven", "pistol", ["fiveseven"]),
    ("tec9", "pistol", ["tec9"]),
    ("cz75", "pistol", ["cz75auto", "cz75a"]),
    ("elite", "pistol", ["dualberettas", "elite"]),
    ("mac10", "smg", ["mac10"]),
    ("mp9", "smg", ["mp9"]),
    ("mp7", "smg", ["mp7"]),
    ("mp5sd", "smg", ["mp5sd"]),
    ("ump45", "smg", ["ump45"]),
    ("p90", "smg", ["p90"]),
    ("bizon", "smg", ["ppbizon", "bizon"]),
    ("nova", "shotgun", ["nova"]),
    ("xm1014", "shotgun", ["xm1014"]),
    ("mag7", "shotgun", ["mag7"]),
    ("sawedoff", "shotgun", ["sawedoff"]),
    ("negev", "mg", ["negev"]),
    ("m249", "mg", ["m249"]),
    ("hegrenade", "grenade", ["highexplosivegrenade", "hegrenade"]),
    ("flashbang", "grenade", ["flashbang"]),
    ("smoke", "grenade", ["smokegrenade"]),
    ("molotov", "grenade", ["molotov"]),
    ("incgrenade", "grenade", ["incendiarygrenade", "incgrenade"]),
    ("decoy", "grenade", ["decoygrenade", "decoy"]),
    ("c4", "c4", ["c4explosive", "c4"]),
    ("taser", "taser", ["zeusx27", "taser"]),
]
WEAPONS = ["none", "other", "knife"] + [w[0] for w in _W]
WEAPON_ID = {w: i for i, w in enumerate(WEAPONS)}
WEAPON_CLASS_OF = {"none": "none", "other": "other", "knife": "knife"}
WEAPON_CLASS_OF.update({w[0]: w[1] for w in _W})
WEAPON_CLASS_ID = [WEAPON_CLASSES.index(WEAPON_CLASS_OF[w]) for w in WEAPONS]
_ALIAS = {alias: w[0] for w in _W for alias in w[2]}
_KNIFE_RE = re.compile(r"knife|bayonet|karambit|dagger|kukri")
_NORM_RE = re.compile(r"[^a-z0-9]")


def weapon_id(name: str | None) -> int:
    if not name or not isinstance(name, str):
        return WEAPON_ID["none"]
    n = name.lower().strip()
    if n.startswith("weapon_"):
        n = n[len("weapon_"):]
    if _KNIFE_RE.search(n):
        return WEAPON_ID["knife"]
    n = _NORM_RE.sub("", n)
    return WEAPON_ID[_ALIAS.get(n, "other")]


# canonical -> CS2 GSI item name (used by the fake-CS2 simulator and tests)
GSI_NAME = {w: f"weapon_{w}" for w in WEAPONS}
GSI_NAME.update({
    "none": "", "other": "weapon_unknown", "m4a4": "weapon_m4a1", "m4a1s": "weapon_m4a1_silencer",
    "galil": "weapon_galilar", "sg553": "weapon_sg556", "usp": "weapon_usp_silencer",
    "p2000": "weapon_hkp2000", "r8": "weapon_revolver", "cz75": "weapon_cz75a",
    "smoke": "weapon_smokegrenade",
})

# --------------------------------------------------------------------------
# Supervised auxiliary horizons ("will this player kill / die within h s")
# --------------------------------------------------------------------------
AUX_HORIZONS_S = [1.0, 2.0, 4.0, 8.0]


# magazine sizes (CS2) for clip_frac; 0 = not a gun
CLIP_MAX = {
    "ak47": 30, "m4a4": 30, "m4a1s": 20, "famas": 25, "galil": 35, "aug": 30, "sg553": 30, "awp": 5,
    "ssg08": 10, "scar20": 20, "g3sg1": 20, "glock": 20, "usp": 12, "p2000": 13, "p250": 13, "deagle": 7,
    "r8": 8, "fiveseven": 20, "tec9": 18, "cz75": 12, "elite": 30, "mac10": 30, "mp9": 30, "mp7": 30,
    "mp5sd": 30, "ump45": 25, "p90": 50, "bizon": 64, "nova": 8, "xm1014": 7, "mag7": 5, "sawedoff": 7,
    "negev": 150, "m249": 100, "taser": 1,
}
CLIP_MAX_ID = [float(CLIP_MAX.get(w, 0)) for w in WEAPONS]
