import json
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.request import ProxyHandler, build_opener

import pytest
from PIL import ImageColor

from app import __version__, tray
from app.config import Settings, load_user_config, save_user_config
from app.model_manager import ModelManager
from app.tray import ManagedServer, TrayController, main, render_tray_icon
from app.updater import RELEASES_LATEST_URL


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_health(server):
    deadline = time.monotonic() + 10
    while not server.health():
        assert not server.error and time.monotonic() < deadline, server.error
        time.sleep(0.02)
    with build_opener(ProxyHandler({})).open(server.health_url, timeout=5) as response:
        assert response.status == 200
        return json.load(response)


@pytest.mark.parametrize(
    "state,color", [("loading", "#ffb323"), ("ready", "#13d897"), ("error", "#ff3659")]
)
def test_icon(state, color):
    image = render_tray_icon(state)
    assert image.mode == "RGBA" and image.size == (64, 64)
    assert image.getpixel((50, 50)) == ImageColor.getcolor(color, "RGBA")
    assert image.getpixel((0, 0))[3] == 0
    assert render_tray_icon(state, 16).size == (16, 16)


def test_progress_and_device_fallback(monkeypatch):
    controller = TrayController(Settings())
    assert controller.status().state == "loading"
    progress = SimpleNamespace(
        status="ok", device="directml", models_ready=False, download_progress=0.43
    )
    monkeypatch.setattr(controller.server, "health", lambda: progress)
    status = controller.status()
    assert "Downloading 43%" in status.summary
    assert "18420" in status.tooltip and "DIRECTML" in status.tooltip
    progress.download_progress = 1
    assert "Loading 100%" in controller.status().tooltip
    progress.models_ready = True
    assert controller.status().state == "ready"
    progress.device = "cpu"
    assert "CPU" in controller.status().summary
    progress.status = "error"
    assert controller.status().state == "error" and "server.log" in controller.status().summary


def test_conflict_is_actionable_and_does_not_contact_other_server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        controller = TrayController(Settings(port=port, skip_model_init=True))
        controller.start()
        try:
            assert controller.status().state == "error"
            assert f"Port {port} is already in use" in controller.status().tooltip
            assert controller.server.thread is None
        finally:
            controller.stop()


def test_switch_rebinds_same_port_and_preserves_settings(tmp_path):
    port = free_port()
    path = tmp_path / "config.json"
    save_user_config(path, {"port": port, "manga_ocr_precision": "fp32"})
    settings = Settings.from_env(
        cli_overrides={
            "data_dir": tmp_path,
            "skip_model_init": True,
            "port": port,
            "host": "127.0.0.1",
        }
    )
    controller = TrayController(settings)
    controller.start()
    try:
        server = controller.server
        assert not wait_for_health(server)["models_ready"]
        assert server.app.state.updater is controller.updater
        for mode in ("cpu", "directml", "auto"):
            prior = controller.server
            thread = prior.thread
            controller.switch_device(mode)
            assert not thread.is_alive() and prior is not controller.server
            assert controller.settings.device_mode == mode
            health = wait_for_health(controller.server)
            assert controller.server.app.state.updater is controller.updater
            assert health["status"] == "ok" and health["download_progress"] == 0
            if mode == "cpu":
                assert health["device"] == "cpu"
            assert load_user_config(path) == {
                "port": port,
                "manga_ocr_precision": "fp32",
                "device_mode": mode,
            }
        with pytest.raises(ValueError):
            controller.switch_device("cuda")
        assert controller.server.thread.is_alive()
    finally:
        controller.stop()
    assert controller.server.thread is None


def test_quit_while_initializing(tmp_path, monkeypatch):
    started = threading.Event()

    def blocked(manager):
        started.set()
        assert manager.cancelled.wait(5)
        return {}

    monkeypatch.setattr(ModelManager, "ensure", blocked)
    server = ManagedServer(Settings(port=free_port(), models_dir=tmp_path, check_updates=False))
    server.start()
    try:
        assert started.wait(5)
        assert not wait_for_health(server)["models_ready"]
        thread = server.thread
    finally:
        server.stop()
    assert not thread.is_alive() and not server.error


def test_load_failure_reaches_tray(tmp_path, monkeypatch):
    def failed(manager):
        raise OSError("offline")

    monkeypatch.setattr(ModelManager, "ensure", failed)
    controller = TrayController(
        Settings(port=free_port(), models_dir=tmp_path, check_updates=False)
    )
    controller.start()
    try:
        wait_for_health(controller.server)
        deadline = time.monotonic() + 5
        while controller.status().state == "loading" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert controller.status().state == "error"
    finally:
        controller.stop()


def test_version_needs_no_gui(tmp_path, capsys):
    path = tmp_path / "version.txt"
    with pytest.raises(SystemExit) as exc:
        main(["--version", "--version-file", str(path)])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == path.read_text("utf-8").strip() == __version__


def test_menu_actions_and_shutdown_order(tmp_path, monkeypatch):
    monkeypatch.setenv("PYSTRAY_BACKEND", "dummy")
    import pystray

    # Exercise real menu callbacks with a synchronous icon instead of a display.
    monkeypatch.setattr(sys, "platform", "linux")
    events = []
    monkeypatch.setattr(tray.webbrowser, "open", events.append)
    monkeypatch.setattr(tray, "_open_path", events.append)
    monkeypatch.setattr(ManagedServer, "start", lambda self: events.append("start"))
    monkeypatch.setattr(ManagedServer, "stop", lambda self: events.append("stop"))

    class TestIcon:
        HAS_NOTIFICATION = True

        def __init__(self, name, icon, title, menu):
            self.menu = menu

        def notify(self, message, title):
            events.append(message)

        def update_menu(self):
            assert self.menu.items[0].text in self.title

        def run(self, setup):
            actions = {item.text: item for item in self.menu}
            actions["Open Health Status"](self)
            actions["Open Models Folder"](self)
            actions["Open Log File"](self)
            modes = {item.text: item for item in actions["Device Mode"].submenu}
            assert list(modes) == ["Auto (Recommended)", "CPU", "DirectML"]
            assert modes["Auto (Recommended)"].checked
            modes["CPU"](self)
            actions["Quit"](self)
            setup(self)
            assert modes["CPU"].checked

        def stop(self):
            events.append("close icon")

    monkeypatch.setattr(pystray, "Icon", TestIcon)
    cfg = Settings(data_dir=tmp_path, models_dir=tmp_path / "models", check_updates=False)
    tray.run_tray(TrayController(cfg))
    assert events == [
        "http://127.0.0.1:18420/health",
        cfg.models_dir,
        tmp_path / "server.log",
        "start",
        "stop",
        "start",
        "Device mode: CPU. Restarting OCR.",
        "stop",
        "close icon",
    ]
    assert cfg.models_dir.is_dir()


@pytest.fixture
def update_tray(tmp_path, monkeypatch):
    monkeypatch.setenv("PYSTRAY_BACKEND", "dummy")
    import pystray

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ManagedServer, "start", lambda self: None)
    opened = []
    monkeypatch.setattr(tray.webbrowser, "open", opened.append)

    def run(*results, manual=False, korean=False, notifications=True):
        fetch = Mock(side_effect=results)
        monkeypatch.setattr("app.updater.fetch_latest_version", fetch)
        monkeypatch.setattr(tray, "_korean_ui", lambda: korean)
        controller = TrayController(Settings(data_dir=tmp_path, check_updates=not manual))
        notices, menus = [], []

        class TestIcon:
            HAS_NOTIFICATION = notifications

            def __init__(self, name, icon, title, menu):
                self.menu = menu

            def update_menu(self):
                menus.append({item.text: item for item in self.menu})

            def notify(self, message, title):
                notices.append((message, list(menus[-1])))

            def run(self, setup):
                actions = {item.text: item for item in self.menu}
                assert not self.menu.items[0].enabled
                assert "Check for Updates" in actions
                assert not any(name.startswith("Update Available") for name in actions)
                if manual:
                    for _ in results:
                        actions["Check for Updates"](self)
                    fetch.assert_not_called()  # The callbacks only enqueue commands.
                else:
                    controller.updater.check()
                actions["Quit"](self)
                setup(self)

            def stop(self):
                pass

        monkeypatch.setattr(pystray, "Icon", TestIcon)
        tray.run_tray(controller)
        assert fetch.call_count == len(results)
        return notices, menus[-1], opened

    return run


def test_tray_update_once_per_version_across_restarts(tmp_path, update_tray):
    marker = tmp_path / ".notified-update-version"
    notices, actions, opened = update_tray("0.2.7")
    label = "Update Available (v0.2.7)"
    assert [message for message, _ in notices] == [
        "Update available: v0.2.7. Open the tray menu to download."
    ]
    assert label in notices[0][1] and marker.read_text("utf-8") == "0.2.7"
    assert not opened
    actions[label](None)
    assert opened == [RELEASES_LATEST_URL]
    assert RELEASES_LATEST_URL == "https://github.com/CR7-siuuu/ai-manga-local-ocr/releases/latest"
    notices, actions, _ = update_tray("0.2.7")
    assert not notices and label in actions
    notices, _, _ = update_tray("0.3.0", korean=True)
    assert [message for message, _ in notices] == [
        "새 버전 v0.3.0가 있습니다. 트레이 메뉴에서 다운로드할 수 있습니다."
    ]
    assert marker.read_text("utf-8") == "0.3.0"


def test_tray_silent_when_offline_current_or_notifications_unavailable(tmp_path, update_tray):
    for result in (TimeoutError(), "0.2.6", "0.2.5"):
        notices, actions, opened = update_tray(result)
        assert not notices and not opened
        assert not any(name.startswith("Update Available") for name in actions)
    notices, actions, _ = update_tray("0.2.7", notifications=False)
    assert not notices and "Update Available (v0.2.7)" in actions
    assert not (tmp_path / ".notified-update-version").exists()


@pytest.mark.parametrize("korean", [False, True])
def test_manual_checks_bypass_cache_and_always_report_result(update_tray, korean):
    notices, actions, opened = update_tray(
        "0.2.6", "0.2.7", "0.2.7", OSError("offline"), manual=True, korean=korean
    )
    current = "최신 버전(v0.2.6)을 사용 중입니다." if korean else "You are up to date (v0.2.6)."
    available = (
        "새 버전 v0.2.7가 있습니다. 트레이 메뉴에서 다운로드할 수 있습니다."
        if korean
        else "Update available: v0.2.7. Open the tray menu to download."
    )
    failed = (
        "업데이트를 확인할 수 없습니다. 인터넷 연결을 확인하세요."
        if korean
        else "Could not check for updates. Check your internet connection."
    )
    assert [message for message, _ in notices] == [current, available, available, failed]
    label = "Update Available (v0.2.7)"
    assert label not in notices[0][1] and label in notices[1][1]
    assert label in actions and not opened
    assert not update_tray("0.2.7")[0]
