"""Per-map model lookup: same architecture, different weights per map (models/maps/<map>.pt)."""

from __future__ import annotations

from pathlib import Path

MODELS_DIR = "models/maps"


def model_path(map_name: str, models_dir: str | Path = MODELS_DIR) -> Path:
    return Path(models_dir) / f"{map_name}.pt"


class MapModels:
    """Same architecture, different weights per map. Loads lazily, caches on the device.
    Falls back to `fallback` (a general checkpoint) for maps without their own model."""

    def __init__(self, models_dir: str | Path = MODELS_DIR, device: str = "cpu",
                 fallback: str | Path | None = None):
        self.dir, self.device, self.fallback = Path(models_dir), device, fallback
        self.cache: dict[str, tuple] = {}

    def available(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.pt"))

    def get(self, map_name: str):
        """-> (net, checkpoint, source_path) or None when nothing fits."""
        from .model import load_checkpoint
        key = map_name or "<unk>"
        if key not in self.cache:
            p = model_path(key, self.dir)
            if not p.exists():
                p = Path(self.fallback) if self.fallback and Path(self.fallback).exists() else None
            self.cache[key] = (*load_checkpoint(p, self.device), p) if p else None
        return self.cache[key]


try:                                   # train/val split helpers live in a private module
    from .splits import SPLITS_FILE, VAL_FRAC, demo_maps, format_splits, split_paths, update_splits  # noqa: F401,E402
except ImportError:
    pass
