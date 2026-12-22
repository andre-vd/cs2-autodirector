"""autodirector CLI.

  autodirector app                           one-click: pick a demo -> CS2 + HLAE -> director view
  autodirector hlae                          start CS2 through HLAE (free-camera shots)
  autodirector install-gsi                   write the CS2 Game State Integration config
  autodirector live                          drive the CS2 camera while you spectate
  autodirector play   <demo.dem>             start a demo in CS2 and direct it live
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_MODEL = "models/director.pt"   # optional general fallback for maps with no model
DEFAULT_PARSED = "data/parsed"         # every parsed demo from the current batches
DEFAULT_MODELS = "models/maps"         # one checkpoint per map: <map>.pt


def cmd_hlae(a):
    """Launch CS2 through HLAE (camera override for the director's free-cam shots)."""
    from . import launcher
    ac = launcher.anticheat_running()
    if ac and not a.ignore_anticheat:
        raise SystemExit(f"anti-cheat is running ({', '.join(ac)}) - quit it before injecting HLAE into CS2")
    hlae = Path(a.hlae_dir) if a.hlae_dir else (launcher.find_hlae() or launcher.install_hlae())
    args = launcher.launch_cs2(hlae, a.netcon_port, a.width, a.height, a.extra)
    print("launching:", " ".join(f'"{x}"' if " " in x else x for x in args), flush=True)


def cmd_app(a):
    from .appui import serve
    serve(a.port, a.netcon_port, a.view_port, not a.no_open)


def cmd_install_gsi(a):
    from .cs2 import install_gsi
    path, changed = install_gsi(a.gsi_port)
    print(f"{'wrote' if changed else 'already up to date'}: {path}")
    if changed:
        print("restart CS2 for it to take effect")


def cmd_live(a, playdemo: str | None = None):
    from .live import run_live
    run_live(a.models, a.model, a.gsi_port, a.netcon_port, a.spec_cmd, a.record, playdemo,
             a.min_dwell, a.switch_cost, device=a.device, dry_run=a.dry_run, steadycam=a.steadycam,
             view_port=a.view_port, open_view=not a.no_open, shots=not a.no_shots,
             spec_modes=tuple(int(x) for x in a.spec_modes.split(",")),
             highlights_dir=None if a.no_replays else a.highlights,
             connect=getattr(a, "connect", None), connect_password=getattr(a, "password", None),
             force_map=getattr(a, "force_map", None))


def cmd_play(a):
    from .live import stage_demo
    rel = stage_demo(a.demo)
    cmd_live(a, playdemo=rel)


def main(argv=None):
    p = argparse.ArgumentParser(prog="autodirector", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    try:                                            # training commands ship only in the private repo
        from .cli_train import register
        register(sub)
    except ImportError:
        pass

    s = sub.add_parser("install-gsi")
    s.add_argument("--gsi-port", type=int, default=3000)
    s.set_defaults(fn=cmd_install_gsi)

    for name, fn in (("live", cmd_live), ("play", cmd_play)):
        s = sub.add_parser(name)
        if name == "play":
            s.add_argument("demo")
        s.add_argument("--models", default=DEFAULT_MODELS)
        s.add_argument("--model", default=DEFAULT_MODEL, help="fallback for maps without their own model")
        s.add_argument("--gsi-port", type=int, default=3000)
        s.add_argument("--netcon-port", type=int, default=2121)
        s.add_argument("--spec-cmd", default=None,
                       help="force a camera command template, e.g. 'spec_player \"{name}\"' or 'slot{key}'")
        s.add_argument("--record", default=None,
                       help="also save raw GSI payloads (a bare file name goes to logs/live/<session>_<name>)")
        s.add_argument("--min-dwell", type=float, default=None)
        s.add_argument("--switch-cost", type=float, default=None)
        s.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                       help="model inference device (cpu keeps the GPU free for CS2 rendering)")
        s.add_argument("--dry-run", action="store_true",
                       help="score and print decisions but never move the camera (to compare with plain CS2)")
        s.add_argument("--view-port", type=int, default=8060,
                       help="localhost live view (status, per-player values, console); 0 = off")
        s.add_argument("--no-open", action="store_true", help="don't open the live view in a browser")
        s.add_argument("--steadycam", type=int, default=2, choices=[0, 1, 2],
                       help="cl_demo_steadycam_enable: 0 off, 1 remove roll, 2 steadycam (smooths demo POV)")
        s.add_argument("--no-shots", action="store_true", help="POV only (no wide / chase filler shots)")
        s.add_argument("--highlights", default="highlights",
                       help="instant replays (multi-kills, won clutches) are saved here, real time + 0.5x slow-mo")
        s.add_argument("--no-replays", action="store_true", help="don't record the replay buffer")
        s.add_argument("--connect", default=None, help="GOTV address (ip:port) or CSTV broadcast url (https://..., sent as playcast)")
        s.add_argument("--password", default=None, help="GOTV password, if any")
        s.add_argument("--force-map", default=None, help="always use this map's model, e.g. de_nuke")
        s.add_argument("--spec-modes", default="2,3,4",
                       help="spec_mode values for first-person,chase,free cam (CS2 Nov 2026: 2,3,4)")
        s.set_defaults(fn=fn)

    s = sub.add_parser("gotv", help="localhost launcher: GOTV address + map model -> live director (CS2 already open)")
    s.add_argument("--port", type=int, default=8070)
    s.add_argument("--netcon-port", type=int, default=2121)
    s.add_argument("--view-port", type=int, default=8060)
    s.add_argument("--no-open", action="store_true")
    s.set_defaults(fn=lambda a: __import__("autodirector.gotvui", fromlist=["serve"]).serve(
        a.port, a.netcon_port, a.view_port, not a.no_open))

    s = sub.add_parser("app", help="one-click app: pick a demo -> CS2 opens under HLAE -> director view in the browser")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--netcon-port", type=int, default=2121)
    s.add_argument("--view-port", type=int, default=8060)
    s.add_argument("--no-open", action="store_true")
    s.set_defaults(fn=cmd_app)

    s = sub.add_parser("hlae", help="launch CS2 through HLAE (needed for free-camera shots)")
    s.add_argument("--hlae-dir", default=None, help="HLAE folder (default: newest ~/HLAE/hlae_*, downloaded if missing)")
    s.add_argument("--ignore-anticheat", action="store_true")
    s.add_argument("--netcon-port", type=int, default=2121)
    s.add_argument("--width", type=int, default=1600)
    s.add_argument("--height", type=int, default=900)
    s.add_argument("--extra", default="", help="extra CS2 launch options")
    s.set_defaults(fn=cmd_hlae)

    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):      # cp1252 consoles/pipes can't print ≤ or player names
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
