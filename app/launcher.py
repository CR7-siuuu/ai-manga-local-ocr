"""Opt-in Windows browser links. Never pass URI data to the CLI or a shell."""

import os
import socket
import subprocess
import sys
from pathlib import Path

from app.config import APP_NAME

_KEY = r"Software\Classes\aimanga-local-ocr"
_COMMAND = _KEY + r"\shell\open\command"
_LABEL = "URL:AI Manga Local OCR"
_LINKS = {"aimanga-local-ocr://start/ocr": "ocr", "aimanga-local-ocr://start/ollama": "ollama"}
FLAG = "--browser-launch"


def supported() -> bool:
    return sys.platform == "win32" and bool(getattr(sys, "frozen", False))


def _command() -> str:
    return f'"{Path(sys.executable).resolve()}" {FLAG} "%1"'


def _read(path, name=""):
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:
            return winreg.QueryValueEx(key, name)
    except FileNotFoundError:
        return None


def enabled() -> bool:
    if not supported():
        return False
    import winreg

    return (
        _read(_KEY) == (_LABEL, winreg.REG_SZ)
        and _read(_KEY, "URL Protocol") == ("", winreg.REG_SZ)
        and _read(_COMMAND) == (_command(), winreg.REG_SZ)
    )


def set_enabled(allow: bool) -> None:
    if not supported():
        raise OSError("Browser launch requires the Windows desktop build.")
    import winreg

    if enabled() == allow:
        return
    root = winreg.HKEY_CURRENT_USER
    if not allow:
        # Never recursively delete subkeys or remove a different app's registration.
        for path in (_COMMAND, _KEY + r"\shell\open", _KEY + r"\shell", _KEY):
            winreg.DeleteKey(root, path)
        return
    old = _read(_COMMAND)
    if _read(_KEY) not in (None, (_LABEL, winreg.REG_SZ)) or (
        old
        and (
            old[1] != winreg.REG_SZ or not old[0].lower().endswith(f'\\{APP_NAME}.exe" {FLAG} "%1"')
        )
    ):
        raise OSError("Browser link is already registered to another application.")
    with winreg.CreateKey(root, _KEY) as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, _LABEL)
        winreg.SetValueEx(key, "URL Protocol", 0, winreg.REG_SZ, "")
    with winreg.CreateKey(root, _COMMAND) as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, _command())


def target(argv: list[str]) -> str | None:
    # Windows URI handlers may receive extra arguments from malformed quotes.
    # Even ordinary desktop flags (e.g. --version-file) must never be parsed here.
    if len(argv) != 2 or argv[0] != FLAG or argv[1] not in _LINKS:
        return None
    return _LINKS[argv[1]] if enabled() else None


def port_busy(port: int) -> bool:
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def ollama_app() -> Path | None:
    if not supported():
        return None
    for name, suffix in (("LOCALAPPDATA", "Programs/Ollama"), ("ProgramFiles", "Ollama")):
        base = os.getenv(name)
        if base and Path(base).is_absolute():
            path = Path(base) / suffix / "ollama app.exe"
            if path.is_file():
                return path
    return None


def start_ollama() -> bool:
    if port_busy(11434):
        return True
    app = ollama_app()
    if not app:
        return False
    # The Windows Ollama app owns its server. Never start a second "serve"
    # process, change system-wide model settings, or search the current directory.
    subprocess.Popen([str(app)], cwd=app.parent, close_fds=True)
    return True
