import hashlib
import importlib
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from app import __version__
from app.config import APP_NAME

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scripts(monkeypatch):
    # Keep the scripts directory distinct from PyPI's "packaging" library.
    monkeypatch.syspath_prepend(str(ROOT / "packaging"))
    return (importlib.import_module("build"), importlib.import_module("smoke_test_frozen"))


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / APP_NAME
    for path in (
        "_internal/pystray/__init__.py",
        "licenses/pystray/COPYING",
        "licenses/pystray/COPYING.LGPL",
        "LICENSE",
        "THIRD_PARTY_LICENSES.md",
        "README_FIRST.txt",
        f"{APP_NAME}.exe",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("fixture", encoding="utf-8")
    return root


def test_version_and_entrypoints():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    assert metadata["version"] == __version__ == "0.1.0"
    assert metadata["scripts"]["manga-local-ocr"] == "app.main:main"
    assert metadata["gui-scripts"]["manga-local-ocr-tray"] == "app.tray:main"


def test_icons(scripts, tmp_path):
    build, _ = scripts
    icon = build.generate(tmp_path)
    assert icon.suffix == (".icns" if sys.platform == "darwin" else ".ico")
    with Image.open(tmp_path / "app.png") as png:
        assert png.size == (512, 512) and png.mode == "RGBA"
    with Image.open(tmp_path / "app.ico") as ico:
        assert ico.ico.sizes() == {(s, s) for s in (16, 32, 48, 64, 128, 256)}
    if sys.platform == "darwin":
        with Image.open(icon) as icns:
            assert icns.size == (1024, 1024)


@pytest.mark.parametrize(
    "platform,machine,expected",
    [
        ("win32", "AMD64", "win-x64"),
        ("darwin", "arm64", "macos-arm64"),
        ("darwin", "x86_64", "macos-x64"),
    ],
)
def test_native_target(scripts, monkeypatch, platform, machine, expected):
    build, _ = scripts
    monkeypatch.setattr(build.sys, "platform", platform)
    monkeypatch.setattr(build.platform, "machine", lambda: machine)
    assert build.native_target() == expected


def test_windows_stages_zip_away_from_running_tray(scripts, tmp_path, monkeypatch):
    build, _ = scripts
    dist = tmp_path / "dist"
    staging = tmp_path / "staging"
    monkeypatch.setattr(build, "DIST", dist)
    assert build.windows_output(staging) == dist
    executable = dist / APP_NAME / f"{APP_NAME}.exe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"existing release")
    assert build.windows_output(staging) == dist

    def locked(path, mode):
        assert path == executable and mode == "r+b"
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", locked)
        assert build.windows_output(staging) == staging
    assert executable.read_bytes() == b"existing release"


def test_no_weights_or_embedded_pystray(scripts, bundle, tmp_path):
    build, _ = scripts
    weight = bundle / "_internal" / "unexpected.ONNX"
    weight.touch()
    with pytest.raises(ValueError, match="weights"):
        build.write_archive(bundle, "win-x64", tmp_path)
    assert not list(tmp_path.glob("*.zip"))
    weight.unlink()
    (bundle / "_internal/pystray/__init__.py").unlink()
    with pytest.raises(ValueError, match="replaceable"):
        build.verify_bundle(bundle)


def test_release_layout_checksum_and_tamper_detection(scripts, bundle, tmp_path):
    build, smoke = scripts
    archive = build.write_archive(bundle, "win-x64", tmp_path)
    assert archive.name == f"{APP_NAME}-{__version__}-win-x64.zip"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert archive.with_suffix(".zip.sha256").read_text("ascii") == f"{digest}  {archive.name}\n"
    with zipfile.ZipFile(archive) as release:
        assert f"{APP_NAME}/{APP_NAME}.exe" in release.namelist()
        assert release.testzip() is None
    smoke.verify_archive(archive)
    archive.write_bytes(archive.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        smoke.verify_archive(archive)
