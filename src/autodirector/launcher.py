"""Everything needed to go from "a demo file" to "CS2 running under HLAE with netcon open":
find / install HLAE, refuse to run next to anti-cheat, decompress demos, read the demo's map, launch CS2.
Used by `autodirector hlae` and the one-click app (appui.py)."""
from __future__ import annotations

import bz2
import gzip
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

from .cs2 import find_csgo_dir

ROOT = Path(__file__).resolve().parents[2]
HLAE_HOME = Path(os.environ.get("AUTODIRECTOR_HLAE_HOME", Path.home() / "HLAE"))
HLAE_RELEASES = "https://api.github.com/repos/advancedfx/advancedfx/releases/latest"
DEMO_EXTS = (".dem", ".dem.zst", ".dem.gz", ".dem.bz2")
NO_WINDOW = 0x08000000

# Anti-cheat that must not be running while a DLL is injected into CS2 (services, processes; lower case).
ANTICHEAT_SERVICES = {"vgc": "Riot Vanguard", "FACEITService": "FACEIT", "ESEADriver2": "ESEA"}
ANTICHEAT_PROCS = {"vgtray.exe": "Riot Vanguard (tray)", "faceit.exe": "FACEIT client",
                   "faceitclient.exe": "FACEIT client", "esea client.exe": "ESEA client"}


# ---------------------------------------------------------------- processes / services
def _run(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=10,
                              creationflags=NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def running_processes() -> set[str]:
    out = _run(["tasklist", "/FO", "CSV", "/NH"])
    return {m.group(1).lower() for m in re.finditer(r'^"([^"]+)"', out, re.M)}


def anticheat_running() -> list[str]:
    """Names of anti-cheat that is active right now (empty = safe to inject HLAE)."""
    found = []
    for svc, name in ANTICHEAT_SERVICES.items():
        if re.search(r"STATE\s+:\s+\d+\s+(RUNNING|START_PENDING)", _run(["sc", "query", svc])):
            found.append(name)
    procs = running_processes()
    found += [name for exe, name in ANTICHEAT_PROCS.items() if exe in procs and name not in found]
    return sorted(set(found))


def steam_running() -> bool:
    return "steam.exe" in running_processes()


def cs2_running() -> bool:
    return "cs2.exe" in running_processes()


def netcon_up(port: int = 2121) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def close_cs2() -> None:
    _run(["taskkill", "/IM", "cs2.exe", "/F"])


# ---------------------------------------------------------------- HLAE
def find_hlae() -> Path | None:
    """AUTODIRECTOR_HLAE (a folder with HLAE.exe), else the newest ~/HLAE/hlae_X_Y_Z."""
    env = os.environ.get("AUTODIRECTOR_HLAE")
    if env and (Path(env) / "HLAE.exe").exists():
        return Path(env)
    if not HLAE_HOME.exists():
        return None
    ver = lambda p: tuple(int(x) for x in re.findall(r"\d+", p.name)) or (0,)
    dirs = sorted((p for p in HLAE_HOME.glob("hlae_*") if (p / "HLAE.exe").exists()), key=ver)
    return dirs[-1] if dirs else None


def latest_hlae_release() -> tuple[str, str]:
    """(tag, zip url) of the newest official HLAE release on GitHub."""
    req = urllib.request.Request(HLAE_RELEASES, headers={"User-Agent": "autodirector",
                                                         "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        rel = json.load(r)
    for a in rel.get("assets", []):
        if re.fullmatch(r"hlae_[\d_]+\.zip", a["name"]):
            return rel["tag_name"], a["browser_download_url"]
    raise RuntimeError(f"no hlae_*.zip in release {rel.get('tag_name')}")


def install_hlae(log=print) -> Path:
    """Download the newest HLAE zip from github.com/advancedfx/advancedfx into ~/HLAE/hlae_X_Y_Z."""
    tag, url = latest_hlae_release()
    name = Path(url).stem                                   # hlae_2_194_0
    dest = HLAE_HOME / name
    if (dest / "HLAE.exe").exists():
        log(f"HLAE {tag} already installed in {dest}")
        return dest
    HLAE_HOME.mkdir(parents=True, exist_ok=True)
    zpath = HLAE_HOME / f"{name}.zip"
    log(f"downloading HLAE {tag} from {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "autodirector"}), timeout=60) as r, \
            open(zpath, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp = HLAE_HOME / f"{name}.extracting"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():                              # no absolute paths / .. in the archive
            if m.startswith(("/", "\\")) or ".." in Path(m).parts:
                raise RuntimeError(f"unsafe path in HLAE zip: {m}")
        z.extractall(tmp)
    exe = next(tmp.rglob("HLAE.exe"), None)
    if exe is None:
        raise RuntimeError("HLAE.exe not found in the downloaded zip")
    shutil.move(str(exe.parent), str(dest))
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"HLAE installed: {dest}")
    return dest


def hlae_outdated(hlae: Path | None) -> str | None:
    """Tag of a newer HLAE release than the installed one, or None (also None when offline)."""
    try:
        tag, url = latest_hlae_release()
    except Exception:
        return None
    return tag if hlae is None or hlae.name != Path(url).stem else None


def launch_cs2(hlae: Path, netcon_port: int = 2121, width: int = 1600, height: int = 900, extra: str = "") -> list[str]:
    """Start CS2 through HLAE (returns immediately). -insecure = VAC off for this session, local demos only."""
    csgo = find_csgo_dir()
    if csgo is None:
        raise RuntimeError("CS2 install not found (Steam library with Counter-Strike Global Offensive)")
    cs2 = csgo.parent / "bin" / "win64" / "cs2.exe"
    cmdline = (f"-steam -insecure -console -sw -w {width} -h {height} -netconport {netcon_port} "
               f"-afxFixNetCon {extra}").strip()
    args = [str(hlae / "HLAE.exe"), "-customLoader", "-noGui", "-autoStart",
            "-hookDllPath", str(hlae / "x64" / "AfxHookSource2.dll"),
            "-programPath", str(cs2), "-cmdLine", cmdline]
    subprocess.Popen(args, cwd=str(hlae))
    return args


def wait_netcon(port: int, timeout: float, alive=lambda: True) -> bool:
    end = time.time() + timeout
    while time.time() < end and alive():
        if netcon_up(port):
            return True
        time.sleep(1.0)
    return False


# ---------------------------------------------------------------- demos
def is_demo(p: Path) -> bool:
    return p.name.lower().endswith(DEMO_EXTS)


def recent_demos(limit: int = 20) -> list[dict]:
    """Newest demos in Downloads / Desktop / Documents (+1 level of subfolders) and CS2's replays folder."""
    home = Path.home()
    roots = [home / "Downloads", home / "Desktop", home / "Documents"]
    csgo = find_csgo_dir()
    if csgo:
        roots.append(csgo / "replays")
    found = {}
    for r in roots:
        if not r.is_dir():
            continue
        for pat in ("*", "*/*"):
            try:
                for p in r.glob(pat):
                    if p.is_file() and is_demo(p):
                        found[str(p)] = p
            except OSError:
                pass
    out = []
    for p in found.values():
        try:
            st = p.stat()
        except OSError:
            continue
        out.append({"path": str(p), "name": p.name, "size": st.st_size, "mtime": st.st_mtime})
    return sorted(out, key=lambda d: -d["mtime"])[:limit]


def stage_dir() -> Path:
    csgo = find_csgo_dir()
    if csgo is None:
        raise RuntimeError("CS2 install not found")
    d = csgo / "autodirector_demos"
    d.mkdir(exist_ok=True)
    return d


def prepare_demo(src: Path, log=print, keep: int = 3) -> Path:
    """Put a playable .dem inside CS2's folder (decompressing .zst/.gz/.bz2), keeping only the last few."""
    d = stage_dir()
    low = src.name.lower()
    stem = src.name[: -len(next(e for e in DEMO_EXTS if low.endswith(e)))]
    stem = re.sub(r"[^A-Za-z0-9_.\-]", "_", stem)[:80] or "demo"   # playdemo-safe name
    dst = d / f"{stem}.dem"
    if not (dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime):
        tmp = dst.with_suffix(".part")
        log(f"preparing {src.name} -> {dst}")
        if low.endswith(".zst"):
            import zstandard
            with open(src, "rb") as f, open(tmp, "wb") as o:
                zstandard.ZstdDecompressor().copy_stream(f, o, read_size=1 << 24, write_size=1 << 24)
        elif low.endswith(".gz"):
            with gzip.open(src, "rb") as f, open(tmp, "wb") as o:
                shutil.copyfileobj(f, o, 1 << 24)
        elif low.endswith(".bz2"):
            with bz2.open(src, "rb") as f, open(tmp, "wb") as o:
                shutil.copyfileobj(f, o, 1 << 24)
        else:
            shutil.copyfile(src, tmp)
        with open(tmp, "rb") as f:
            magic = f.read(8)
        if magic != b"PBDEMS2\x00":
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"{src.name} is not a CS2 demo")
        os.replace(tmp, dst)
    olds = sorted((p for p in d.glob("*.dem") if p != dst), key=lambda p: p.stat().st_mtime)
    for p in olds[:max(0, len(olds) - (keep - 1))]:
        p.unlink(missing_ok=True)
    return dst


def demo_map(dem: Path) -> str:
    from demoparser2 import DemoParser
    return DemoParser(str(dem)).parse_header().get("map_name", "")


AWPY_DATA_RELEASE = 2000943        # map geometry (line of sight) + nav meshes the shot libraries were built with


def map_data_ready(map_name: str) -> bool:
    try:
        import awpy.data as ad
        return ad.mesh_path(map_name, AWPY_DATA_RELEASE).exists()
    except Exception:
        return False


def ensure_map_data(map_name: str, log=print) -> None:
    """Download awpy's map geometry (~150 MB, once) - the model's line-of-sight features need it."""
    if map_data_ready(map_name):
        return
    import awpy.data as ad
    log(f"downloading map geometry (awpy-data {AWPY_DATA_RELEASE}, ~150 MB, one time)")
    ad.update(AWPY_DATA_RELEASE)
    if not map_data_ready(map_name):
        raise RuntimeError(f"map geometry for {map_name} is missing after the download")


def installed_maps(models_dir: str | Path = ROOT / "models" / "maps") -> list[str]:
    return sorted(p.stem for p in Path(models_dir).glob("de_*.pt"))
