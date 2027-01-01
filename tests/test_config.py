import logging
import os
import sys
from pathlib import Path

import pytest

from app.cli import configure_logging, parse_args
from app.config import APP_NAME, Settings, default_data_dir, load_user_config, save_user_config


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in list(os.environ):
        if key.startswith("OCR_"):
            monkeypatch.delenv(key)


def test_source_defaults():
    root = Path(__file__).resolve().parents[1]
    assert default_data_dir() == root
    assert Settings().models_dir == root / "models"


def test_update_preferences(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    assert Settings.from_env(path).check_updates is True
    save_user_config(path, {"check_updates": False})
    assert Settings.from_env(path).check_updates is False
    monkeypatch.setenv("OCR_CHECK_UPDATES", "1")
    assert Settings.from_env(path).check_updates is True
    save_user_config(path, {"check_updates": True})
    for value in ("0", "false", " NO "):
        monkeypatch.setenv("OCR_CHECK_UPDATES", value)
        assert Settings.from_env(path).check_updates is False
    path.write_text('{"check_updates": "false"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid check_updates"):
        Settings.from_env(path)


@pytest.mark.parametrize(
    "platform,subdir,variable",
    [
        ("win32", "AppData/Local", "LOCALAPPDATA"),
        ("darwin", "Library/Application Support", None),
        ("linux", ".local/share", "XDG_DATA_HOME"),
    ],
)
def test_frozen_directory(tmp_path, monkeypatch, platform, subdir, variable):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    if variable:
        monkeypatch.delenv(variable, raising=False)
    assert default_data_dir() == tmp_path / subdir / APP_NAME
    if variable:
        monkeypatch.setenv(variable, str(tmp_path))
        assert Settings.from_env().models_dir == tmp_path / APP_NAME / "models"


def test_priority_and_cli(tmp_path, monkeypatch):
    prefs = tmp_path / "config.json"
    assert load_user_config(prefs) == {}
    monkeypatch.setenv("OCR_DATA_DIR", str(tmp_path))
    settings = Settings.from_env()
    assert settings.data_dir == tmp_path and settings.models_dir == tmp_path / "models"
    assert (
        settings.port == 18420 and settings.device_mode == "auto" and not settings.skip_model_init
    )
    config = {"port": 19000, "device_mode": "cpu", "manga_ocr_precision": "fp32"}
    save_user_config(prefs, config)
    cfg = Settings.from_env()
    assert (cfg.port, cfg.device_mode, cfg.manga_ocr_precision) == (19000, "cpu", "fp32")
    monkeypatch.setenv("OCR_PORT", "19001")
    monkeypatch.setenv("OCR_DEVICE", "AUTO")
    monkeypatch.setenv("OCR_MANGA_PRECISION", "int8")
    monkeypatch.setenv("OCR_SKIP_MODEL_INIT", "1")
    monkeypatch.setenv("OCR_MODELS_DIR", str(tmp_path / "cache"))
    cfg = Settings.from_env(config_path=prefs)
    assert cfg.skip_model_init and cfg.models_dir == tmp_path / "cache"
    assert (cfg.port, cfg.device_mode, cfg.manga_ocr_precision) == (19001, "auto", "int8")
    args = parse_args(
        [
            "--port",
            "19002",
            "--host",
            "::1",
            "--device",
            "directml",
            "--precision",
            "fp32",
            "--data-dir",
            str(tmp_path / "other"),
            "--models-dir",
            str(tmp_path),
            "--skip-model-init",
        ]
    )
    cfg = Settings.from_env(cli_overrides=vars(args))
    assert cfg.port == 19002 and cfg.host == "::1" and cfg.device_mode == "directml"
    assert cfg.manga_ocr_precision == "fp32" and cfg.models_dir == tmp_path
    assert cfg.data_dir == tmp_path / "other" and cfg.skip_model_init
    assert not Settings.from_env(cli_overrides={"skip_model_init": False}).skip_model_init
    aliases = Settings.from_env(prefs, {"device": "cpu", "precision": "fp32"})
    assert aliases.device_mode == "cpu" and aliases.manga_ocr_precision == "fp32"
    assert load_user_config(prefs) == config


@pytest.mark.parametrize(
    "invalid",
    [
        {"host": "0.0.0.0"},
        {"port": True},
        {"port": -1},
        {"port": 65536},
        {"port": 3.5},
        {"device_mode": "cuda"},
        {"manga_ocr_precision": "fp16"},
        {"check_updates": 0},
        {"check_updates": "false"},
        {"check_updates": None},
        [],
    ],
)
def test_invalid_config_fails_before_replace(tmp_path, invalid):
    path = tmp_path / "config.json"
    save_user_config(path, {"port": 18420})
    with pytest.raises((TypeError, ValueError)):
        save_user_config(path, invalid)
    assert load_user_config(path) == {"port": 18420}
    path.write_text("invalid", encoding="utf-8")
    with pytest.raises(ValueError, match="config.json"):
        load_user_config(path)


def test_atomic_save_cleanup(tmp_path, monkeypatch):
    path = tmp_path / "prefs" / "config.json"
    save_user_config(path, {"name": "테스트"})

    def denied(self, dest):
        assert self.parent == dest.parent
        raise PermissionError

    monkeypatch.setattr(Path, "replace", denied)
    with pytest.raises(PermissionError):
        save_user_config(path, {"port": 1000})
    assert load_user_config(path) == {"name": "테스트"}
    assert list(path.parent.iterdir()) == [path]


def test_extension_preferences_from_file(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    save_user_config(path, {"allow_dev_extensions": False, "allowed_extension_ids": ["custom"]})
    cfg = Settings.from_env(path)
    assert cfg.allows("chrome-extension://custom") and not cfg.allows("chrome-extension://other")
    monkeypatch.setenv("OCR_ALLOWED_EXTENSION_IDS", "other")
    assert Settings.from_env(path).allows("chrome-extension://other")


def test_file_logger(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "server.log"
    monkeypatch.setattr(logging, "root", logging.RootLogger(logging.WARNING))
    configure_logging(path, console=False)
    (handler,) = logging.root.handlers
    try:
        assert handler.maxBytes == 2 * 1024 * 1024 and handler.backupCount == 3
        logging.getLogger().info("日本語")
        handler.doRollover()
        assert "日本語" in path.with_suffix(".log.1").read_text("utf-8")
    finally:
        handler.close()
