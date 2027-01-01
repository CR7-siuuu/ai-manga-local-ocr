"""Server and layout settings. Network access is restricted to loopback."""

import json
import os
import re
import sys
from dataclasses import dataclass, field
from ipaddress import ip_address
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, get_args

Device = Literal["auto", "cpu", "directml"]
Precision = Literal["int8", "fp32"]
OFFICIAL_ID = "pcphipgeglfflbhmhdgdkfffkoiapoeb"
APP_NAME = "ai-manga-local-ocr"


def default_data_dir() -> Path:
    if not getattr(sys, "frozen", False):
        return Path(__file__).resolve().parent.parent
    if sys.platform == "win32":
        base = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share")
    return base / APP_NAME


def data_directory(override: Path | None = None) -> Path:
    return Path(override or os.getenv("OCR_DATA_DIR") or default_data_dir()).expanduser().resolve()


def _validate(data: dict) -> None:
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON object")
    host = data.get("host", "127.0.0.1")
    if not isinstance(host, str) or (host != "localhost" and not ip_address(host).is_loopback):
        raise ValueError("OCR_HOST must be a loopback address")
    port = data.get("port", 18420)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid OCR_PORT (expected integer 1-65535)")
    if data.get("device_mode", "auto") not in get_args(Device):
        raise ValueError("Invalid OCR_DEVICE")
    if data.get("manga_ocr_precision", "int8") not in get_args(Precision):
        raise ValueError("Invalid OCR_MANGA_PRECISION")
    if "models_dir" in data and not isinstance(data["models_dir"], str):
        raise ValueError("Invalid models_dir")
    if "allow_dev_extensions" in data and type(data["allow_dev_extensions"]) is not bool:
        raise ValueError("Invalid allow_dev_extensions")
    if "check_updates" in data and type(data["check_updates"]) is not bool:
        raise ValueError("Invalid check_updates")
    ids = data.get("allowed_extension_ids", [])
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise ValueError("Expected an array of allowed_extension_ids")


def load_user_config(config_path: Path) -> dict:
    try:
        data = json.loads(config_path.read_text(encoding="utf-8-sig"))
        _validate(data)
        return data
    except FileNotFoundError:
        return {}
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {config_path}: {exc}") from exc


def save_user_config(config_path: Path, data: dict) -> None:
    _validate(data)
    content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=config_path.parent, delete=False) as out:
            temp = Path(out.name)
            out.write(content)
        temp.replace(config_path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 18420
    device_mode: Device = "auto"
    manga_ocr_precision: Precision = "int8"
    models_dir: Path = field(default_factory=lambda: default_data_dir() / "models")
    allowed_extension_ids: frozenset[str] = field(default_factory=lambda: frozenset({"*"}))
    allow_dev_extensions: bool = True
    slice_threshold: int = 2000
    slice_ratio: float = 2.2
    slice_height: int = 1400
    overlap: int = 160
    data_dir: Path = field(default_factory=default_data_dir)
    skip_model_init: bool = False
    config_path: Path | None = None
    check_updates: bool = True

    def __post_init__(self):
        _validate(
            {
                "host": self.host,
                "port": self.port,
                "device_mode": self.device_mode,
                "manga_ocr_precision": self.manga_ocr_precision,
                "check_updates": self.check_updates,
            }
        )
        if not 0 <= self.overlap < self.slice_height:
            raise ValueError("Invalid slice overlap")

    def allows(self, origin: str) -> bool:
        match = re.fullmatch(r"chrome-extension://([a-z0-9_-]+)", origin)
        if not match:
            return False
        ext_id = match[1]
        return (
            ext_id == OFFICIAL_ID
            or ext_id in self.allowed_extension_ids
            or (self.allow_dev_extensions and "*" in self.allowed_extension_ids)
        )

    @classmethod
    def from_env(cls, config_path: Path | None = None, cli_overrides: dict | None = None):
        args = {k: v for k, v in (cli_overrides or {}).items() if v is not None}
        for flag, field_name in (("device", "device_mode"), ("precision", "manga_ocr_precision")):
            if flag in args:
                args.setdefault(field_name, args[flag])
        directory = data_directory(args.get("data_dir"))
        config = load_user_config(config_path or directory / "config.json")

        def option(name, variable, default):
            return args.get(name, os.environ.get(variable, config.get(name, default)))

        models = option("models_dir", "OCR_MODELS_DIR", directory / "models")
        skip = args.get("skip_model_init", os.getenv("OCR_SKIP_MODEL_INIT", "0"))
        ids = option("allowed_extension_ids", "OCR_ALLOWED_EXTENSION_IDS", ["*"])
        if isinstance(ids, str):
            ids = ids.split(",")
        dev = option("allow_dev_extensions", "OCR_ALLOW_DEV_EXTENSIONS", True)
        updates = option("check_updates", "OCR_CHECK_UPDATES", cls.check_updates)
        return cls(
            host=option("host", "OCR_HOST", cls.host),
            port=int(option("port", "OCR_PORT", cls.port)),
            device_mode=option("device_mode", "OCR_DEVICE", cls.device_mode).lower(),
            manga_ocr_precision=option(
                "manga_ocr_precision", "OCR_MANGA_PRECISION", cls.manga_ocr_precision
            ).lower(),
            data_dir=directory,
            config_path=config_path,
            models_dir=Path(models).expanduser().resolve(),
            skip_model_init=str(skip).lower() in ("1", "true", "yes"),
            check_updates=str(updates).strip().lower() not in ("0", "false", "no"),
            allowed_extension_ids=frozenset(i.strip() for i in ids if i.strip()),
            allow_dev_extensions=str(dev).lower() in ("1", "true", "yes"),
        )
