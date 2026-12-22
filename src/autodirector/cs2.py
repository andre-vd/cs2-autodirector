"""CS2 install discovery, GSI config install, and the netcon console client."""

from __future__ import annotations

import re
import socket
import threading
import time
from collections import deque
from pathlib import Path

CS2_SUBDIR = Path("steamapps/common/Counter-Strike Global Offensive/game/csgo")
GSI_CFG_NAME = "gamestate_integration_autodirector.cfg"


def _steam_roots() -> list[Path]:
    roots = []
    try:
        import winreg
        for hive, key in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
                          (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam")):
            try:
                with winreg.OpenKey(hive, key) as k:
                    for val in ("SteamPath", "InstallPath"):
                        try:
                            roots.append(Path(winreg.QueryValueEx(k, val)[0]))
                        except OSError:
                            pass
            except OSError:
                pass
    except ImportError:
        pass
    roots += [Path(r"C:\Program Files (x86)\Steam"), Path.home() / ".steam/steam",
              Path.home() / ".local/share/Steam"]
    out = []
    for r in roots:
        vdf = r / "steamapps/libraryfolders.vdf"
        if vdf.exists():
            for m in re.finditer(r'"path"\s+"([^"]+)"', vdf.read_text(encoding="utf-8", errors="ignore")):
                out.append(Path(m.group(1).replace("\\\\", "\\")))
        out.append(r)
    seen, uniq = set(), []
    for p in out:
        if str(p).lower() not in seen:
            seen.add(str(p).lower())
            uniq.append(p)
    return uniq


def find_csgo_dir() -> Path | None:
    for root in _steam_roots():
        d = root / CS2_SUBDIR
        if d.exists():
            return d
    return None


def install_gsi(port: int = 3000, csgo_dir: Path | None = None) -> tuple[Path, bool]:
    """Write the GSI config. Returns (path, changed). CS2 must be restarted if changed."""
    csgo_dir = csgo_dir or find_csgo_dir()
    if csgo_dir is None:
        raise FileNotFoundError("Could not find CS2 install (game/csgo)")
    cfg = f'''"autodirector"
{{
 "uri"       "http://127.0.0.1:{port}"
 "timeout"   "1.0"
 "buffer"    "0.0"
 "throttle"  "0.05"
 "heartbeat" "5.0"
 "data"
 {{
  "provider"               "1"
  "map"                    "1"
  "round"                  "1"
  "player_id"              "1"
  "player_state"           "1"
  "player_position"        "1"
  "allplayers_id"          "1"
  "allplayers_state"       "1"
  "allplayers_match_stats" "1"
  "allplayers_weapons"     "1"
  "allplayers_position"    "1"
  "phase_countdowns"       "1"
  "bomb"                   "1"
  "allgrenades"            "1"
 }}
}}
'''
    path = csgo_dir / "cfg" / GSI_CFG_NAME
    old = path.read_text(encoding="utf-8") if path.exists() else None
    if old != cfg:
        path.write_text(cfg, encoding="utf-8")
        return path, True
    return path, False


class Netcon:
    """Line-based TCP console (CS2 launched with -netconport <port>)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 2121):
        self.host, self.port = host, port
        self.sock: socket.socket | None = None
        self.lines: deque[str] = deque(maxlen=500)
        self.total = 0                 # lines received so far (the deque is usually full of console spam)
        self.on_line = None            # optional callback per console line (live view)
        self._lock = threading.Lock()

    def connect(self, timeout: float = 2.0) -> bool:
        try:
            s = socket.create_connection((self.host, self.port), timeout=timeout)
            s.settimeout(None)
            self.sock = s
            self.generation = getattr(self, "generation", 0) + 1     # bumps on every (re)connect
            threading.Thread(target=self._reader, args=(s,), daemon=True).start()
            return True
        except OSError:
            self.sock = None
            return False

    def _reader(self, s: socket.socket):
        buf = b""
        while True:
            try:
                chunk = s.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            *done, buf = buf.split(b"\n")
            for ln in done:
                text = ln.decode("utf-8", errors="replace").rstrip("\r")
                self.lines.append(text)
                self.total += 1
                cb = getattr(self, "on_line", None)
                if cb:
                    try:
                        cb(text)
                    except Exception:
                        pass
        if self.sock is s:
            self.sock = None

    def mark(self) -> int:
        return self.total

    def since(self, mark: int) -> list[str]:
        """Console lines received after mark() (as far as the buffer still holds them)."""
        new = self.total - mark
        if new <= 0:
            return []
        lines = list(self.lines)
        return lines[-min(new, len(lines)):]

    def send(self, cmd: str) -> bool:
        with self._lock:
            for _ in range(2):
                if self.sock is None and not self.connect():
                    return False
                try:
                    self.sock.sendall((cmd + "\n").encode("utf-8"))
                    return True
                except OSError:
                    self.sock = None
            return False

    def wait_connect(self, every: float = 2.0, log=print):
        while not self.connect():
            log(f"waiting for CS2 netcon on {self.host}:{self.port} "
                f"(launch options: -netconport {self.port} -tools -insecure; on Windows -netconport only "
                f"works with -tools, see ValveSoftware/csgo-osx-linux#3603) ...")
            time.sleep(every)
