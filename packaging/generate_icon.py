"""Generate application icons from the same vector-like artwork as the tray."""

import sys
from pathlib import Path

from app.tray import render_tray_icon

ROOT = Path(__file__).resolve().parents[1]
ICO_SIZES = (16, 32, 48, 64, 128, 256)


def generate(directory: Path = ROOT / "build" / "icons") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    icon = render_tray_icon("ready", 512)
    icon.save(directory / "app.png")
    icon.save(directory / "app.ico", sizes=[(s, s) for s in ICO_SIZES])
    if sys.platform == "darwin":
        render_tray_icon("ready", 1024).save(directory / "app.icns")
        return directory / "app.icns"
    return directory / "app.ico"


if __name__ == "__main__":
    print(generate())
