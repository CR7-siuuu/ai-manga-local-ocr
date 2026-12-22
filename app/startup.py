"""Opt-in Windows sign-in for the current user's tray application."""

import sys
from pathlib import Path

_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_VALUE = "AIMangaLocalOCR"


def startup_command() -> str:
    executable = Path(sys.executable).resolve()
    if getattr(sys, "frozen", False):
        return f'"{executable}"'
    pythonw = executable.with_name("pythonw.exe")
    return f'"{pythonw if pythonw.is_file() else executable}" -m app.tray'


def is_startup_enabled() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_QUERY_VALUE) as key:
            command, kind = winreg.QueryValueEx(key, _VALUE)
    except FileNotFoundError:
        return False
    return kind == winreg.REG_SZ and command == startup_command()


def set_startup_enabled(enabled: bool) -> None:
    if sys.platform != "win32":
        raise OSError("Start with Windows is only available on Windows.")
    import winreg

    if enabled:
        if is_startup_enabled():
            return
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, _VALUE, 0, winreg.REG_SZ, startup_command())
    else:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
                winreg.DeleteValue(key, _VALUE)
        except FileNotFoundError:
            pass
