import gzip
from pathlib import Path

import pytest

from autodirector import launcher

HEADER = b"PBDEMS2\x00" + b"\x00" * 64


def test_is_demo():
    for n in ("a.dem", "B.DEM", "x.dem.zst", "x.dem.gz", "x.dem.bz2"):
        assert launcher.is_demo(Path(n))
    for n in ("a.zip", "a.rar", "dem", "a.dem.txt"):
        assert not launcher.is_demo(Path(n))


def test_prepare_demo_decompresses_and_sanitises(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    stage.mkdir()
    monkeypatch.setattr(launcher, "stage_dir", lambda: stage)
    src = tmp_path / "my match; quit.dem.gz"
    src.write_bytes(gzip.compress(HEADER))
    out = launcher.prepare_demo(src, log=lambda *_: None)
    assert out.parent == stage and out.read_bytes() == HEADER
    assert ";" not in out.name and " " not in out.name and out.suffix == ".dem"


def test_prepare_demo_zst_and_keeps_last_few(tmp_path, monkeypatch):
    zstd = pytest.importorskip("zstandard")
    stage = tmp_path / "stage"
    stage.mkdir()
    monkeypatch.setattr(launcher, "stage_dir", lambda: stage)
    for i in range(4):
        (stage / f"old{i}.dem").write_bytes(HEADER)
    src = tmp_path / "new.dem.zst"
    src.write_bytes(zstd.ZstdCompressor().compress(HEADER))
    launcher.prepare_demo(src, log=lambda *_: None, keep=3)
    assert len(list(stage.glob("*.dem"))) == 3 and (stage / "new.dem").exists()


def test_prepare_demo_rejects_non_cs2(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "stage_dir", lambda: tmp_path)
    src = tmp_path / "fake.dem.gz"
    src.write_bytes(gzip.compress(b"HL2DEMO\x00rest"))
    with pytest.raises(RuntimeError, match="not a CS2 demo"):
        launcher.prepare_demo(src, log=lambda *_: None)
    assert not list(tmp_path.glob("*.part"))


def test_installed_maps_ships_models():
    assert "de_dust2" in launcher.installed_maps()
