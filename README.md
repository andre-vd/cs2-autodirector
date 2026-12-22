# CS2 Auto Director

An AI camera operator for CS2 demos: it reads the game state and cuts to whoever is about to get a kill,
with wide and chase shots in between.

## Quick start (Windows)

You need: Windows 10/11, Steam with CS2 installed, ~4 GB free disk. An NVIDIA GPU is not required.

1. **Download**: green **Code** button → **Download ZIP**, unzip it anywhere (or `git clone` it).
2. **Quit anti-cheat first**: FACEIT and Riot Vanguard must be fully closed (tray icon → Exit; Vanguard may
   need a reboot with it disabled). The app refuses to start while they run.
3. **Start Steam**, then double-click **`Start Director.bat`**. The first run installs
   [uv](https://docs.astral.sh/uv/) and the Python packages (PyTorch is ~2.5 GB), then opens
   **http://127.0.0.1:8080** in your browser.
4. Pick a demo (recent ones from Downloads are listed, or **Browse…**; `.dem`, `.dem.zst`, `.dem.gz`,
   `.dem.bz2`) and press **Launch**. The app downloads [HLAE](https://www.advancedfx.org/) from its official
   GitHub if needed, opens CS2 through it, plays the demo, and shows the director view in the page.

Maps: Ancient, Anubis, Cache, Dust2, Inferno, Mirage, Nuke.

## Important

CS2 is started with `-insecure` (VAC off) and HLAE injects into it. That is only for watching demos offline:
don't join online matches from that CS2 window, and don't run FACEIT / Vanguard while it is open.
If HLAE shows an error dialog right after a CS2 update, wait for a new HLAE release - the app picks it up
automatically.

## Command line

```
uv run autodirector app                  # the one-click app (what Start Director.bat runs)
uv run autodirector hlae                 # just start CS2 through HLAE
uv run autodirector play path\to\demo.dem # direct a demo in an already-open CS2
uv run autodirector gotv                 # direct a live GOTV / CSTV broadcast
```

Instant replays of multi-kills and clutches are saved to `highlights/` if you tick the option and have
[ffmpeg](https://ffmpeg.org/) installed.
