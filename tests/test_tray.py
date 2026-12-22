import json
import socket
import sys
import threading
import time
from types import SimpleNamespace
from urllib.request import ProxyHandler, build_opener

import pytest
from PIL import ImageColor

from app import __version__, tray
from app.config import Settings, load_user_config, save_user_config
from app.model_manager import ModelManager
from app.tray import ManagedServer, TrayController, main, render_tray_icon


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
        for mode in ("cpu", "directml", "auto"):
            prior = controller.server
            thread = prior.thread
            controller.switch_device(mode)
            assert not thread.is_alive() and prior is not controller.server
            assert controller.settings.device_mode == mode
            health = wait_for_health(controller.server)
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
    server = ManagedServer(Settings(port=free_port(), models_dir=tmp_path))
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
    controller = TrayController(Settings(port=free_port(), models_dir=tmp_path))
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
    cfg = Settings(data_dir=tmp_path, models_dir=tmp_path / "models")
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
