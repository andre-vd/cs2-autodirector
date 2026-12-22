"""Instant replays for live spectating: a rolling screen buffer + highlight detection.

ReplayBuffer   ffmpeg records the CS2 window continuously (Windows Graphics Capture, NVENC) into
               2 s segments named by wall-clock time; segments older than `keep_s` are deleted.
               clip(t0, t1, name) cuts that window out once the segments are complete and writes
               <name>.mp4 (real time) and <name>_slowmo.mp4 (0.5x).
Highlights     watches the live frames: multi-kills (>= 3 kills by one player in a round, saved once
               the spree is over) and won clutches (last player alive vs >= 2, team wins the round).

Works the same for live GOTV spectating and demo playback - nothing is rewound, the clip is
whatever the director put on screen.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

SEG_S = 2.0


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import os
    p = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
    return str(p) if p.exists() else None


class ReplayBuffer:
    def __init__(self, out_dir: str | Path, buf_dir: str | Path | None = None, keep_s: float = 120.0,
                 fps: int = 60, window_exe: str = "cs2.exe", log=print):
        self.out = Path(out_dir)
        self.buf = Path(buf_dir) if buf_dir else self.out / "_buffer"
        self.keep_s, self.fps, self.window_exe, self.log = keep_s, fps, window_exe, log
        self.ffmpeg = find_ffmpeg()
        self.proc: subprocess.Popen | None = None
        self.stop_ev = threading.Event()

    @property
    def ok(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> bool:
        if self.ffmpeg is None:
            self.log("[replay] ffmpeg not found - instant replays disabled")
            return False
        self.buf.mkdir(parents=True, exist_ok=True)
        for f in self.buf.glob("seg_*.ts"):
            f.unlink(missing_ok=True)
        src = (f"gfxcapture=window_exe=(?i){self.window_exe}:capture_cursor=0:max_framerate={self.fps},"
               f"hwdownload,format=bgra")
        args = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-filter_complex", src,
                "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "21", "-g", str(self.fps // 2),
                "-pix_fmt", "yuv420p", "-f", "segment", "-segment_time", str(SEG_S), "-reset_timestamps", "1",
                "-strftime", "1", str(self.buf / "seg_%Y%m%d_%H%M%S.ts")]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=open(self.buf / "ffmpeg.log", "w"), creationflags=0x08000000)
        threading.Thread(target=self._cleanup, daemon=True).start()
        time.sleep(1.5)
        if not self.ok:
            self.log(f"[replay] capture failed to start (see {self.buf / 'ffmpeg.log'})")
            return False
        self.log(f"[replay] recording CS2 window into a {self.keep_s:.0f}s buffer; highlights -> {self.out}")
        return True

    def stop(self):
        self.stop_ev.set()
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"q")
                self.proc.stdin.flush()
                self.proc.wait(5)
            except Exception:
                self.proc.kill()

    @staticmethod
    def _seg_time(p: Path) -> float:
        return datetime.strptime(p.stem[4:], "%Y%m%d_%H%M%S").timestamp()

    def _cleanup(self):
        while not self.stop_ev.wait(5.0):
            cut = time.time() - self.keep_s
            for f in self.buf.glob("seg_*.ts"):
                try:
                    if self._seg_time(f) < cut:
                        f.unlink()
                except (ValueError, OSError):
                    pass

    def clip(self, t0: float, t1: float, name: str, slowmo: float = 0.5):
        """t0/t1: wall-clock seconds (time.time()). Runs in the background."""
        threading.Thread(target=self._clip, args=(t0, t1, name, slowmo), daemon=True).start()

    def _clip(self, t0, t1, name, slowmo):
        # wait for the segment holding t1 to be closed
        while time.time() < t1 + SEG_S + 0.8 and not self.stop_ev.is_set():
            time.sleep(0.2)
        segs = sorted(self.buf.glob("seg_*.ts"), key=self._seg_time)
        use = [s for s in segs if t0 - SEG_S <= self._seg_time(s) <= t1]
        if not use:
            self.log(f"[replay] no buffered video for {name}")
            return
        start = self._seg_time(use[0])
        lst = self.buf / f"{name}.txt"
        lst.write_text("".join(f"file '{s.resolve().as_posix()}'\n" for s in use), encoding="utf-8")
        self.out.mkdir(parents=True, exist_ok=True)
        real = self.out / f"{name}.mp4"
        slow = self.out / f"{name}_slowmo.mp4"
        ss, dur = max(0.0, t0 - start), t1 - t0
        # trim on the input side so both outputs see exactly [t0, t1]
        base = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                "-ss", f"{ss:.2f}", "-t", f"{dur:.2f}", "-i", str(lst)]
        enc = ["-c:v", "h264_nvenc", "-cq", "20", "-an"]
        r1 = subprocess.run(base + enc + [str(real)], capture_output=True, creationflags=0x08000000)
        r2 = subprocess.run(base + ["-vf", f"setpts={1 / slowmo:.3f}*PTS,framerate=fps={self.fps}"] + enc + [str(slow)],
                            capture_output=True, creationflags=0x08000000)
        lst.unlink(missing_ok=True)
        if r1.returncode == 0 and r2.returncode == 0:
            self.log(f"[replay] saved {real.name} + {slow.name} ({dur:.0f}s)")
        else:
            self.log(f"[replay] clip failed: {(r1.stderr or r2.stderr)[-300:]!r}")


class Highlights:
    """Detects multi-kills and won clutches from live frames (GSI) and asks the buffer for clips."""

    def __init__(self, buffer: ReplayBuffer, min_kills: int = 3, spree_gap_s: float = 6.0,
                 pre_s: float = 4.0, post_s: float = 2.5, max_s: float = 45.0, log=print):
        self.buf, self.min_kills, self.gap, self.pre, self.post, self.max_s, self.log = (
            buffer, min_kills, spree_gap_s, pre_s, post_s, max_s, log)
        self.reset_round()

    def reset_round(self):
        self.kills: dict[str, list[float]] = {}
        self.saved_multi: set[str] = set()
        self.clutch = None            # (key, vs, start_wall)
        self.round_done = False

    def _name(self, frame, key):
        return frame.names[frame.keys.index(key)] if key in frame.keys else str(key)

    def _save(self, t0, t1, label, frame, rnd):
        t0 = max(t0, t1 - self.max_s)
        stamp = datetime.now().strftime("%H%M%S")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
        name = f"{stamp}_{frame.map_name}_r{rnd}_{safe}"
        self.log(f"[replay] highlight: {label} - saving {t1 - t0:.0f}s")
        self.buf.clip(t0, t1, name)

    def update(self, frame, payload: dict, now_wall: float, now_game: float | None = None):
        """now_wall cuts the video (the recording runs on real time); now_game judges gaps, so a
        slowed or paused demo doesn't end a spree early."""
        g = now_wall if now_game is None else now_game
        rnd_info = payload.get("round") or {}
        rnd = (payload.get("map") or {}).get("round", "?")
        phase = rnd_info.get("phase") or frame.phase
        if phase == "freezetime":
            if self.kills or self.clutch:
                self.reset_round()
            return
        for k, _v in frame.events or ():
            if k:
                self.kills.setdefault(k, []).append((now_wall, g))
        alive = frame.raw[:, 0] > 0.5
        team = frame.raw[:, 1] > 0.5
        keys = [k for k in frame.keys]
        if self.clutch is None and phase in ("live", "bomb"):
            for side in (False, True):
                mine = [i for i, k in enumerate(keys) if k and alive[i] and team[i] == side]
                theirs = [i for i, k in enumerate(keys) if k and alive[i] and team[i] != side]
                if len(mine) == 1 and len(theirs) >= 2:
                    self.clutch = (keys[mine[0]], len(theirs), now_wall, "CT" if side else "T")
        # multi-kill finished: no new kill for spree_gap_s (or round over)
        for k, ts in self.kills.items():
            if len(ts) >= self.min_kills and k not in self.saved_multi:
                if g - ts[-1][1] >= self.gap or phase == "over":
                    if self.clutch and self.clutch[0] == k:
                        continue                       # let the clutch clip cover it
                    self.saved_multi.add(k)
                    n = len(ts)
                    lab = {3: "3k", 4: "4k", 5: "ace"}.get(n, f"{n}k")
                    self._save(ts[0][0] - self.pre, ts[-1][0] + self.post, f"{self._name(frame, k)}_{lab}", frame, rnd)
        if phase == "over" and not self.round_done:
            self.round_done = True
            win = rnd_info.get("win_team")
            if self.clutch and win == self.clutch[3]:
                key, vs, t0, _side = self.clutch
                n = len(self.kills.get(key, []))
                self._save(t0 - self.pre, now_wall + self.post, f"{self._name(frame, key)}_1v{vs}_clutch"
                           + (f"_{n}k" if n >= 2 else ""), frame, rnd)
