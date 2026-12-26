import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from app import launcher, tray


class Registry:
    HKEY_CURRENT_USER = object()
    REG_SZ = 1

    def __init__(self):
        self.keys = {}

    def OpenKey(self, root, path):
        assert root is self.HKEY_CURRENT_USER
        if path not in self.keys:
            raise FileNotFoundError
        return nullcontext(self.keys[path])

    def CreateKey(self, root, path):
        for n in range(3, len(path.split("\\")) + 1):
            self.keys.setdefault("\\".join(path.split("\\")[:n]), {})
        return self.OpenKey(root, path)

    def DeleteKey(self, root, path):
        assert root is self.HKEY_CURRENT_USER
        del self.keys[path]

    def QueryValueEx(self, key, name):
        if name not in key:
            raise FileNotFoundError
        return key[name]

    def SetValueEx(self, key, name, reserved, kind, value):
        key[name] = (value, kind)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    reg = Registry()
    monkeypatch.setitem(sys.modules, "winreg", reg)
    monkeypatch.setattr(launcher, "supported", lambda: True)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "OCR App" / "ai-manga-local-ocr.exe"))
    return reg


def test_user_opt_in_and_disable(registry):
    args = [launcher.FLAG, "aimanga-local-ocr://start/ocr"]
    assert launcher.target(args) is None and not registry.keys
    launcher.set_enabled(True)
    launcher.set_enabled(True)
    assert launcher.enabled() and launcher.target(args) == "ocr"
    assert registry.keys[launcher._COMMAND][""][0] == (f'"{sys.executable}" --browser-launch "%1"')
    assert all(key.startswith(r"Software\Classes\aimanga-local-ocr") for key in registry.keys)
    launcher.set_enabled(False)
    launcher.set_enabled(False)
    assert not registry.keys


def test_never_replace_foreign_handler(registry):
    registry.keys[launcher._KEY] = {"": ("foreign", 1)}
    with pytest.raises(OSError):
        launcher.set_enabled(True)
    launcher.set_enabled(False)
    assert registry.keys[launcher._KEY][""] == ("foreign", 1)


@pytest.mark.parametrize("suffix", ["", "?arg=1", "/evil", "#evil", "%22", "\\", " "])
def test_reject_extra_parameters(registry, tmp_path, suffix):
    launcher.set_enabled(True)
    uri = "aimanga-local-ocr://start/ocr" + suffix
    out = tmp_path / "unexpected"
    assert tray.main([launcher.FLAG, uri, "--version-file", str(out)]) == 2
    assert not out.exists()
    if suffix:
        assert tray.main([launcher.FLAG, uri]) == 2


def test_ollama_only_starts_known_app_once(registry, monkeypatch, tmp_path):
    launcher.set_enabled(True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("ProgramFiles", raising=False)
    calls = []
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda args, **kw: calls.append(args))
    monkeypatch.setattr(launcher, "port_busy", lambda port: bool(calls))
    monkeypatch.setattr(tray, "startup_settings", lambda _: pytest.fail("no OCR here"))
    args = [launcher.FLAG, "aimanga-local-ocr://start/ollama"]
    assert tray.main(args) == 1
    app = tmp_path / "Programs" / "Ollama" / "ollama app.exe"
    app.parent.mkdir(parents=True)
    app.touch()
    assert tray.main(args) == tray.main(args) == 0
    assert calls == [[str(app)]]


def test_ocr_ignores_duplicate_launch(registry, monkeypatch):
    launcher.set_enabled(True)
    monkeypatch.setattr(tray, "startup_settings", lambda _: SimpleNamespace(port=18420))
    monkeypatch.setattr(launcher, "port_busy", lambda port: port == 18420)
    monkeypatch.setattr(tray, "run_tray", lambda _: pytest.fail("duplicate tray"))
    assert tray.main([launcher.FLAG, "aimanga-local-ocr://start/ocr"]) == 0
