import sys
from contextlib import nullcontext

import pytest

from app import startup, tray
from app.config import Settings

RUN = r"Software\Microsoft\Windows\CurrentVersion\Run"
NAME = "AIMangaLocalOCR"


class FakeRegistry:
    HKEY_CURRENT_USER = object()
    REG_SZ = 1
    KEY_QUERY_VALUE = 1
    KEY_SET_VALUE = 2

    def __init__(self):
        self.values = None
        self.writes = 0
        self.denied = False

    def OpenKey(self, hive, path, reserved, access):
        assert hive is self.HKEY_CURRENT_USER and path == RUN and reserved == 0
        if self.denied:
            raise PermissionError
        if self.values is None:
            raise FileNotFoundError
        return nullcontext(access)

    def CreateKeyEx(self, hive, path, reserved, access):
        if self.values is None:
            self.values = {}
        return self.OpenKey(hive, path, reserved, access)

    def QueryValueEx(self, key, name):
        assert key == self.KEY_QUERY_VALUE and name == NAME
        if name not in self.values:
            raise FileNotFoundError
        return self.values[name]

    def SetValueEx(self, key, name, reserved, kind, data):
        assert key == self.KEY_SET_VALUE and name == NAME and not reserved
        self.values[name] = (data, kind)
        self.writes += 1

    def DeleteValue(self, key, name):
        assert key == self.KEY_SET_VALUE and name == NAME
        if name not in self.values:
            raise FileNotFoundError
        del self.values[name]
        self.writes += 1


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    # Replace the entire module before any startup code runs, including on real Windows.
    fake = FakeRegistry()
    monkeypatch.setitem(sys.modules, "winreg", fake)
    monkeypatch.setattr(sys, "platform", "win32")
    return fake


def test_source_and_frozen_commands(tmp_path, monkeypatch):
    folder = tmp_path / "OCR App"
    folder.mkdir()
    python = folder / "python.exe"
    pythonw = folder / "pythonw.exe"
    python.touch()
    monkeypatch.setattr(sys, "executable", str(python))
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert startup.startup_command() == f'"{python.resolve()}" -m app.tray'
    pythonw.touch()
    assert startup.startup_command() == f'"{pythonw.resolve()}" -m app.tray'
    exe = folder / "ai-manga-local-ocr.exe"
    exe.touch()
    monkeypatch.setattr(sys, "frozen", True)
    monkeypatch.setattr(sys, "executable", str(folder / ".." / folder.name / exe.name))
    assert startup.startup_command() == f'"{exe.resolve()}"'


def test_enable_disable_idempotently(registry):
    assert not startup.is_startup_enabled()
    startup.set_startup_enabled(False)
    assert registry.values is None
    startup.set_startup_enabled(True)
    assert registry.values == {NAME: (startup.startup_command(), registry.REG_SZ)}
    assert startup.is_startup_enabled()
    registry.values["OtherApp"] = ("keep", registry.REG_SZ)
    startup.set_startup_enabled(True)
    assert registry.writes == 1
    startup.set_startup_enabled(False)
    startup.set_startup_enabled(False)
    assert not startup.is_startup_enabled()
    assert registry.values == {"OtherApp": ("keep", registry.REG_SZ)}
    assert registry.writes == 2


def test_repair_stale_path_and_propagate_access_errors(registry):
    registry.values = {NAME: ('"old.exe"', registry.REG_SZ)}
    assert not startup.is_startup_enabled()
    startup.set_startup_enabled(True)
    assert startup.is_startup_enabled()
    registry.denied = True
    with pytest.raises(PermissionError):
        startup.set_startup_enabled(False)
    assert registry.writes == 1


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_unsupported_platform_never_uses_registry(monkeypatch, registry, platform):
    monkeypatch.setattr(sys, "platform", platform)
    registry.denied = True
    assert not startup.is_startup_enabled()
    with pytest.raises(OSError, match="only available on Windows"):
        startup.set_startup_enabled(True)
    assert registry.values is None


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_tray_visibility_live_checkbox_and_error(monkeypatch, registry, platform):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("PYSTRAY_BACKEND", "dummy")
    import pystray

    notices = []

    class TestIcon:
        HAS_NOTIFICATION = True

        def __init__(self, name, icon, title, menu):
            self.menu = menu

        def run(self, setup):
            actions = {item.text: item for item in self.menu}
            if platform != "win32":
                assert "Start with Windows" not in actions
                return
            item = actions["Start with Windows"]
            assert item.checked is False
            item(self)
            assert item.checked is True and startup.is_startup_enabled()
            item(self)
            assert item.checked is False and not startup.is_startup_enabled()
            registry.denied = True
            assert item.checked is False
            item(self)
            assert len(notices) == 1 and "Start with Windows" in notices[0]
            assert registry.writes == 2

        def notify(self, message, title):
            notices.append(message)

    monkeypatch.setattr(pystray, "Icon", TestIcon)
    tray.run_tray(tray.TrayController(Settings(skip_model_init=True)))
