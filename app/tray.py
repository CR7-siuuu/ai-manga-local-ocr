"""Desktop entry point. The GUI backend is imported only when a tray is requested."""

import asyncio
import errno
import logging
import multiprocessing
import os
import signal
import socket
import subprocess
import sys
import threading
import webbrowser
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, Queue
from typing import Literal

import uvicorn
from PIL import Image, ImageDraw

from app import launcher
from app.cli import parse_args, startup_settings
from app.config import APP_NAME, Device, Settings, load_user_config, save_user_config
from app.schemas import Health
from app.startup import is_startup_enabled, set_startup_enabled
from app.updater import RELEASES_LATEST_URL, UpdateChecker, UpdateInfo

log = logging.getLogger(__name__)
TITLE = "AI Manga Local OCR"
State = Literal["loading", "ready", "error"]
COLORS = {"loading": "#ffb323", "ready": "#13d897", "error": "#ff3659"}


def render_tray_icon(state: State, size: int = 64) -> Image.Image:
    """A speech balloon, hand-drawn 文 and a high-contrast status light, without fonts."""
    scale = max(4, (size * 2 + 63) // 64)
    canvas = Image.new("RGBA", (64 * scale, 64 * scale))
    draw = ImageDraw.Draw(canvas)

    def points(*values):
        return tuple(value * scale for value in values)

    indigo = "#4338ca"
    draw.rounded_rectangle(points(1, 1, 61, 61), 16 * scale, fill=indigo)
    draw.rounded_rectangle(points(9, 10, 51, 43), 9 * scale, fill="white")
    draw.polygon(points(17, 40, 17, 51, 30, 41), fill="white")
    for line in [
        (28, 15, 31, 19),
        (17, 22, 43, 22),
        (23, 23, 28, 31, 40, 37),
        (37, 23, 32, 31, 20, 37),
    ]:
        draw.line(points(*line), fill=indigo, width=4 * scale, joint="curve")
    draw.ellipse(points(36, 36, 64, 64), fill="#171543")
    draw.ellipse(points(39, 39, 61, 61), fill=COLORS[state])
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


class ManagedServer:
    """Own the listening socket and a single Uvicorn thread for one configuration."""

    def __init__(self, settings: Settings, updater: UpdateChecker | None = None):
        self.settings = settings
        self.updater = updater
        self.host = "127.0.0.1" if settings.host == "localhost" else settings.host
        self.error = ""
        self.thread = None

    @property
    def health_url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.settings.port}/health"

    def start(self) -> None:
        if self.thread is not None:
            raise RuntimeError("Server already started")
        sock = socket.socket(socket.AF_INET6 if ":" in self.host else socket.AF_INET)
        try:
            if sys.platform != "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.settings.port))
            from app.main import create_app

            self.app = create_app(
                self.settings,
                idle_seconds=180,
                isolated=sys.platform == "win32",
                updater=self.updater,
            )
            config = uvicorn.Config(
                self.app,
                host=self.host,
                port=self.settings.port,
                log_config=None,
                proxy_headers=False,
                loop="asyncio",
                http="h11",
                ws="none",
                lifespan="on",
            )
            self.server = uvicorn.Server(config)
            self.server.install_signal_handlers = lambda: None
            sock.listen()
            self.thread = threading.Thread(target=self._run, args=(sock,), name="ocr-server")
            self.thread.start()
        except BaseException as exc:
            sock.close()
            self.thread = None
            if isinstance(exc, OSError) and exc.errno == errno.EADDRINUSE:
                raise OSError(
                    f"Port {self.settings.port} is already in use. Quit the other server "
                    "or change port in config.json."
                ) from exc
            raise

    def _run(self, sock: socket.socket) -> None:
        try:
            with sock:
                log.info(
                    "Starting %s (device mode: %s)", self.health_url, self.settings.device_mode
                )
                # Windows Proactor can strand a pending body write on Connection: close.
                # The companion only needs TCP, so use a per-thread selector loop.
                asyncio.run(
                    self.server.serve(sockets=[sock]), loop_factory=asyncio.SelectorEventLoop
                )
            if not self.server.should_exit:
                self.error = "Server stopped unexpectedly. Check server.log."
        except (SystemExit, Exception):
            log.exception("Server failed")
            self.error = "Server failed. Check server.log."

    def health(self) -> Health | None:
        if self.thread and self.server.started:
            return self.app.state.snapshot()
        return None

    def stop(self) -> None:
        if self.thread:
            self.server.should_exit = True
            # Wake any outstanding /ocr that is waiting for a first-run download.
            manager = getattr(self.app.state, "manager", None)
            if manager:
                manager.cancelled.set()
            self.thread.join()
            self.thread = None


@dataclass(frozen=True)
class TrayStatus:
    state: State
    summary: str

    @property
    def tooltip(self) -> str:
        return f"{TITLE} | {self.summary}"[:127]


class TrayController:
    """All start/switch/stop operations are serialized by the tray worker."""

    def __init__(self, settings: Settings):
        self.settings = settings
        # Keep the same cache and any pending check across device switches.
        self.updater = UpdateChecker()
        self.server = ManagedServer(settings, self.updater)

    def start(self):
        try:
            self.server.start()
        except Exception as exc:
            log.exception("Could not start server")
            self.server.error = str(exc) or "Startup failed. Check server.log."

    def status(self) -> TrayStatus:
        if self.server.error:
            return TrayStatus("error", self.server.error)
        health = self.server.health()
        port = self.settings.port
        if health is None:
            return TrayStatus(
                "loading", f"Starting 0% | {self.settings.device_mode.upper()} | :{port}"
            )
        info = f"{int(health.download_progress * 100)}% | {health.device.upper()} | :{port}"
        if health.status == "error":
            return TrayStatus("error", f"Model error | {info} | Check server.log")
        if health.models_ready:
            return TrayStatus("ready", f"Ready {info}")
        label = "Loading" if health.download_progress == 1 else "Downloading"
        if self.settings.skip_model_init:
            label = "Models disabled"
        return TrayStatus("loading", f"{label} {info}")

    def switch_device(self, mode: Device) -> None:
        settings = replace(self.settings, device_mode=mode)
        path = settings.config_path or settings.data_dir / "config.json"
        save_user_config(path, {**load_user_config(path), "device_mode": mode})
        self.stop()
        self.settings = settings
        self.server = ManagedServer(settings, self.updater)
        self.start()

    def stop(self):
        self.server.stop()


def _open_path(path: Path):
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def _korean_ui() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes

    return ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x12


def run_tray(controller: TrayController) -> None:
    import pystray
    from pystray import Menu, MenuItem

    if sys.platform == "darwin":
        # All AppKit mutations must happen on its main event loop.
        from PyObjCTools.AppHelper import callAfter as dispatch
    else:

        def dispatch(fn, *args):
            fn(*args)

    commands: Queue[Device | Literal["check_updates"] | None] = Queue()
    settings = controller.settings
    status = controller.status()
    update_info = UpdateInfo()
    update_marker = settings.data_dir / ".notified-update-version"
    try:
        notified_version = update_marker.read_text("utf-8").strip()
    except (OSError, UnicodeError):
        notified_version = None

    def open_models():
        settings.models_dir.mkdir(parents=True, exist_ok=True)
        _open_path(settings.models_dir)

    def device(label, mode):
        return MenuItem(
            label,
            lambda: commands.put(mode),
            checked=lambda _: controller.settings.device_mode == mode,
            radio=True,
        )

    def startup_checked(_):
        try:
            return is_startup_enabled()
        except OSError:
            return False  # Keep the menu usable even if registry access is restricted.

    def toggle_startup():
        try:
            set_startup_enabled(not is_startup_enabled())
        except OSError:
            log.exception("Could not change Start with Windows")
            notify("Could not change Start with Windows. Check your account permissions.")

    def launch_checked(_):
        try:
            return launcher.enabled()
        except OSError:
            return False

    def toggle_launch():
        try:
            launcher.set_enabled(not launcher.enabled())
        except OSError:
            log.exception("Could not change browser launch")
            notify("Could not change Enable browser launch. Check server.log.")

    menu = Menu(
        MenuItem(lambda _: status.summary, None, enabled=False),
        Menu.SEPARATOR,
        MenuItem(
            "Open Health Status",
            lambda: webbrowser.open(controller.server.health_url),
            enabled=lambda _: not controller.server.error,
            default=True,
        ),
        MenuItem("Open Models Folder", open_models),
        MenuItem("Open Log File", lambda: _open_path(settings.data_dir / "server.log")),
        MenuItem(
            "Device Mode",
            Menu(
                device("Auto (Recommended)", "auto"),
                device("CPU", "cpu"),
                device("DirectML", "directml"),
            ),
        ),
        MenuItem(
            "Start with Windows",
            toggle_startup,
            checked=startup_checked,
            visible=sys.platform == "win32",
        ),
        MenuItem(
            "Enable browser launch",
            toggle_launch,
            checked=launch_checked,
            visible=launcher.supported(),
        ),
        MenuItem(
            lambda _: f"Update Available (v{update_info.latest_version})",
            lambda: webbrowser.open(RELEASES_LATEST_URL),
            visible=lambda _: update_info.update_available,
        ),
        MenuItem("Check for Updates", lambda: commands.put("check_updates")),
        Menu.SEPARATOR,
        MenuItem("Quit", lambda: commands.put(None)),
    )
    icon = pystray.Icon(APP_NAME, render_tray_icon("loading"), status.tooltip, menu)

    def notify(message):
        if icon.HAS_NOTIFICATION:
            try:
                icon.notify(message[:255], TITLE)
                return True
            except Exception:
                log.warning("Tray notification failed", exc_info=True)
        return False

    def first_run_notice():
        if not launcher.supported():
            return
        marker = settings.data_dir / ".startup-tip-v1"
        try:
            if marker.exists() or (startup_checked(None) and launch_checked(None)):
                return
            message = (
                "트레이 아이콘을 우클릭하세요. 로그인 때 OCR을 켜려면 Start with Windows, "
                "브라우저에서 OCR과 Ollama를 실행하려면 Enable browser launch를 선택하세요."
                if _korean_ui()
                else "Right-click the tray icon. Choose Start with Windows to run OCR at sign-in "
                "or Enable browser launch to let browser links start OCR and Ollama."
            )
            if notify(message):
                marker.touch()
        except OSError:
            log.warning("Could not save startup notice", exc_info=True)

    def show_update(info: UpdateInfo, manual: bool = False):
        nonlocal update_info, notified_version
        update_info = info
        icon.update_menu()
        if info.error:
            if manual:
                notify(
                    "업데이트를 확인할 수 없습니다. 인터넷 연결을 확인하세요."
                    if _korean_ui()
                    else "Could not check for updates. Check your internet connection."
                )
            return
        if not info.update_available:
            if manual:
                notify(
                    f"최신 버전(v{info.current_version})을 사용 중입니다."
                    if _korean_ui()
                    else f"You are up to date (v{info.current_version})."
                )
            return
        version = info.latest_version
        if not version or (not manual and version == notified_version):
            return
        message = (
            f"새 버전 v{version}가 있습니다. 트레이 메뉴에서 다운로드할 수 있습니다."
            if _korean_ui()
            else f"Update available: v{version}. Open the tray menu to download."
        )
        if notify(message) and version != notified_version:
            notified_version = version
            try:
                update_marker.write_text(version, encoding="utf-8")
            except OSError:
                log.debug("Could not save update notice")

    def update(current):
        nonlocal status
        if current.state != status.state:
            icon.icon = render_tray_icon(current.state)
        status = current
        icon.title = status.tooltip
        icon.visible = True
        icon.update_menu()
        if current.state == "error":
            notify(current.summary)

    def worker(_icon):
        try:
            dispatch(update, status)
            controller.start()
            if not controller.server.error:
                dispatch(first_run_notice)
            previous = None
            previous_info = UpdateInfo()
            while True:
                current = controller.status()
                if current != previous:
                    dispatch(update, current)
                    previous = current
                info = controller.updater.snapshot()
                if info != previous_info:
                    dispatch(show_update, info)
                    previous_info = info
                try:
                    mode = commands.get(timeout=0.6 if current.state == "loading" else 3)
                except Empty:
                    continue
                if mode is None:
                    break
                if mode == "check_updates":
                    previous_info = controller.updater.check(force=True)
                    dispatch(show_update, previous_info, True)
                    continue
                try:
                    controller.switch_device(mode)
                    previous = None
                    if not controller.server.error:
                        dispatch(notify, f"Device mode: {mode.upper()}. Restarting OCR.")
                except (ValueError, OSError):
                    log.exception("Failed to save device mode")
                    dispatch(notify, "Cannot save config.json. Check server.log.")
        except Exception:
            log.exception("Tray worker failed")
        finally:
            # A windowed app starts Python teardown as soon as Icon.run returns.
            # Let asyncio finish shutting down its executor before ending the UI loop.
            controller.stop()
            dispatch(icon.stop)

    try:
        icon.run(setup=worker)
    finally:
        commands.put(None)


def run_headless(server: ManagedServer, shutdown_file: Path | None = None) -> int:
    stopped = threading.Event()
    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.signal(sig, lambda *_: stopped.set()) for sig in signals}
    try:
        server.start()
        while not stopped.wait(0.2):
            if server.error:
                log.error(server.error)
                return 1
            # A windowed Windows process has no console for Ctrl+C. An opt-in
            # sentinel lets a supervising process request a real lifespan shutdown.
            if shutdown_file and shutdown_file.exists():
                break
    finally:
        server.stop()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return int(bool(server.error))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    browser = argv[:1] == [launcher.FLAG]
    if browser:
        try:
            action = launcher.target(argv)
            if action == "ollama":
                return 0 if launcher.start_ollama() else 1
            if action != "ocr":
                return 2
        except OSError:
            return 1
        argv = []
    args = parse_args(argv, desktop=True)
    try:
        cfg = startup_settings(args)
        if browser and launcher.port_busy(cfg.port):
            return 0
        if args.no_tray:
            return run_headless(ManagedServer(cfg), args.shutdown_file)
        run_tray(TrayController(cfg))
        return 0
    except Exception as exc:
        log.exception("Startup failed")
        if not browser and not args.no_tray and sys.platform == "win32":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, str(exc), TITLE, 0x10)
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
