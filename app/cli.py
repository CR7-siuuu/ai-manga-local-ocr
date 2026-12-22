"""Options shared by the headless API and the desktop launcher."""

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import get_args

from app import __version__
from app.config import APP_NAME, Device, Precision, Settings, data_directory, save_user_config


def _redact_llm_query(record: logging.LogRecord) -> bool:
    # Uvicorn logs (client, method, request target, HTTP version, status).
    # Even a rejected base_url can contain accidentally pasted credentials.
    args = record.args
    if record.name == "uvicorn.access" and isinstance(args, tuple) and len(args) == 5:
        target = args[2]
        if isinstance(target, str) and target.startswith("/llm/"):
            record.args = (*args[:2], target.partition("?")[0], *args[3:])
    return True


def configure_logging(log_path: Path | None, console: bool = True) -> None:
    handlers = []
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(log_path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
        )
    if console and sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    for handler in handlers:
        handler.addFilter(_redact_llm_query)
    logging.basicConfig(
        level=logging.INFO,
        handlers=handlers,
        force=True,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def parse_args(argv=None, *, desktop=False) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=APP_NAME if desktop else "manga-local-ocr")
    parser.add_argument("--version", action="store_true", help="show version and exit")
    parser.add_argument("--version-file", type=Path, help="write version to a file and exit")
    parser.add_argument("--host", help="loopback only (default 127.0.0.1)")
    parser.add_argument("--port", type=int, help="listening port (default 18420)")
    parser.add_argument("--device", dest="device_mode", choices=get_args(Device))
    parser.add_argument("--precision", dest="manga_ocr_precision", choices=get_args(Precision))
    parser.add_argument("--data-dir", type=Path, help="directory for config.json, logs and models")
    parser.add_argument("--models-dir", type=Path, help="override just the model cache")
    parser.add_argument(
        "--skip-model-init",
        action="store_true",
        default=None,
        help="serve health and local LLM requests without downloading or loading OCR models",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        default=not desktop,
        help="run headless (always on for manga-local-ocr)",
    )
    if desktop:
        parser.add_argument(
            "--shutdown-file",
            type=Path,
            help="in headless mode, stop gracefully when this file appears",
        )
    args = parser.parse_args(argv)
    if args.version or args.version_file:
        if args.version_file:
            args.version_file.write_text(__version__ + "\n", encoding="utf-8")
        if sys.stdout is not None:
            print(__version__)
        parser.exit()
    return args


def startup_settings(args: argparse.Namespace) -> Settings:
    log_path = data_directory(args.data_dir) / "server.log"
    configure_logging(log_path, console=args.no_tray)
    cfg = Settings.from_env(cli_overrides=vars(args))
    config_path = cfg.data_dir / "config.json"
    if getattr(sys, "frozen", False) and not config_path.exists():
        # Never persist a one-off port, cache path or other command-line override.
        save_user_config(
            config_path,
            {
                "port": Settings.port,
                "device_mode": Settings.device_mode,
                "manga_ocr_precision": Settings.manga_ocr_precision,
            },
        )
    return cfg
