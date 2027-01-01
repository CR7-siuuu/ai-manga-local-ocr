import base64
import io
from threading import Event

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from app.config import OFFICIAL_ID, Settings
from app.main import CLIENT, create_app
from app.model_manager import ModelManager
from app.schemas import Block, OCRRequest
from app.updater import UpdateChecker

ORIGIN = "chrome-extension://" + OFFICIAL_ID


def test_skip_models_is_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(ModelManager, "ensure", lambda _: pytest.fail("cache or network access"))
    monkeypatch.setattr(UpdateChecker, "check_async", lambda _: pytest.fail("update check"))
    models = tmp_path / "models"
    with TestClient(create_app(Settings(models_dir=models, skip_model_init=True))) as client:
        response = client.get("/health")
        assert response.status_code == 200
        health = response.json()
        assert health["status"] == "ok"
        assert health["latest_version"] is None and health["update_available"] is False
        assert health["models_ready"] is False and health["download_progress"] == 0.0
        assert client.post("/ocr", json={"image_base64": "x"}).status_code == 503
    assert not models.exists()


def test_health_reads_cached_update_without_waiting(monkeypatch):
    started, release = Event(), Event()

    def fetch():
        started.set()
        if not release.wait(5):
            raise TimeoutError
        return "v0.2.7"

    monkeypatch.setattr(ModelManager, "ensure", lambda _: {})
    checker = UpdateChecker(fetcher=fetch)
    server = create_app(Settings(device_mode="cpu"), idle_seconds=30, updater=checker)
    with TestClient(server) as client:
        try:
            assert started.wait(2)
            pending = client.get("/health").json()
            assert pending["latest_version"] is None and pending["update_available"] is False
        finally:
            release.set()
        assert checker.check().update_available
        health = client.get("/health").json()
        assert health["version"] == "0.2.6"
        assert health["latest_version"] == "0.2.7" and health["update_available"] is True


def test_check_updates_disabled_at_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(ModelManager, "ensure", lambda _: {})
    monkeypatch.setattr(UpdateChecker, "check_async", lambda _: pytest.fail("update check"))
    monkeypatch.delenv("OCR_SKIP_MODEL_INIT", raising=False)
    monkeypatch.setenv("OCR_CHECK_UPDATES", "0")
    cfg = Settings.from_env(tmp_path / "config.json")
    assert not cfg.check_updates and not cfg.skip_model_init
    with TestClient(create_app(cfg, idle_seconds=30)) as client:
        health = client.get("/health").json()
        assert health["latest_version"] is None and health["update_available"] is False


def blank():
    out = io.BytesIO()
    Image.new("RGB", (128, 128), "white").save(out, "WEBP")
    return base64.b64encode(out.getvalue()).decode()


def test_health_ready(api_client):
    # First OCR waits for the background model task, health remains available while it runs.
    init = api_client.get("/health")
    assert init.status_code == 200 and 0 <= init.json()["download_progress"] <= 1
    assert api_client.post("/ocr", json={"image_base64": blank()}).json()["blocks"] == []
    body = api_client.get("/health", headers={"Origin": ORIGIN})
    assert body.headers["access-control-allow-origin"] == ORIGIN
    data = body.json()
    assert data["status"] == "ok" and data["models_ready"]
    assert data["download_progress"] == 1 and data["version"] == "0.2.6"
    assert data["device"] == "cpu" and "cpu" in data["available_providers"]
    assert data["engines"] == {
        "detector": "paddleocr-det-v4",
        "ja": "manga-ocr-onnx-int8",
        "multilingual": "paddleocr-rec-v4-v5",
    }
    assert data["supported_langs"] == [
        "auto",
        "ja",
        "en",
        "zh-CN",
        "zh-TW",
        "ko",
        "es",
        "fr",
        "de",
        "pt",
        "it",
        "ru",
        "ar",
        "th",
        "vi",
        "tr",
    ]


@pytest.mark.parametrize(
    "origin",
    [
        "http://evil.com",
        "https://example.org",
        "null",
        "",
        "http://localhost:18420",
        ORIGIN + ".example.org",
        ORIGIN + "/test",
        ORIGIN + "@evil",
        "moz-extension://abc",
    ],
)
def test_web_origin_rejected_before_parsing(api_client, origin):
    headers = {"Origin": origin, "X-MT-Client": CLIENT}
    assert api_client.get("/health", headers=headers).status_code == 403
    denial = api_client.post("/ocr", headers=headers, content=b"invalid json")
    assert denial.status_code == 403 and "access-control-allow-origin" not in denial.headers
    assert api_client.options("/ocr", headers=headers).status_code == 403


def test_preflight_and_client_header(api_client):
    headers = {"Origin": ORIGIN}
    preflight = api_client.options(
        "/ocr",
        headers={
            **headers,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-mt-client",
        },
    )
    assert preflight.status_code == 204
    assert "X-MT-Client" in preflight.headers["access-control-allow-headers"]
    assert preflight.headers["access-control-allow-origin"] == ORIGIN
    payload = {"image_base64": "data:image/webp;base64," + blank()}
    assert api_client.post("/ocr", headers=headers, json=payload).status_code == 403
    for value, status in [("wrong", 403), (CLIENT, 200)]:
        headers["X-MT-Client"] = value
        assert api_client.post("/ocr", headers=headers, json=payload).status_code == status
    assert (
        api_client.post("/ocr", headers=[("origin", ORIGIN), ("origin", ORIGIN)]).status_code == 403
    )


def test_extension_config(monkeypatch):
    dev = "chrome-extension://" + "a" * 32
    assert Settings().allows(dev)
    monkeypatch.setenv("OCR_ALLOW_DEV_EXTENSIONS", "false")
    monkeypatch.setenv("OCR_ALLOWED_EXTENSION_IDS", "*, " + "b" * 32)
    cfg = Settings.from_env()
    assert not cfg.allows(dev)
    assert cfg.allows(ORIGIN) and cfg.allows("chrome-extension://" + "b" * 32)
    assert not cfg.allows("https://example.org")
    for bad in ({"host": "0.0.0.0"}, {"device_mode": "cuda"}, {"overlap": 1400}):
        with pytest.raises(ValueError):
            Settings(**bad)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"image_base64": ""},
        {"image_base64": "!!!"},
        {"image_base64": "aGVsbG8="},
        {"image_base64": "data:text/plain;base64," + blank()},
        {"image_base64": blank(), "source_lang": "unknown"},
        {"image_base64": blank(), "reading_direction": "up"},
        {"image_base64": blank(), "skip_sfx": "yes"},
    ],
)
def test_invalid_payload(api_client, payload):
    assert api_client.post("/ocr", json=payload).status_code == 422


def test_opt_in_counts_without_changing_ocr_body(api_client):
    payload = {"image_base64": blank()}
    headers = {"Origin": ORIGIN, "X-MT-Client": CLIENT}
    for path in ("/ocr", "/ocr?diagnostics=1", "/ocr"):
        result = api_client.post(path, headers=headers, json=payload)
        assert result.status_code == 200
        assert set(result.json()) == {"elapsed_ms", "blocks"}
        assert result.json()["blocks"] == []
        if "?" in path:
            assert result.headers["X-MT-OCR-Counts"] == "detected=0,groups=0,recognized=0,sfx=0"
            assert result.headers["Access-Control-Expose-Headers"] == "X-MT-OCR-Counts"
        else:
            assert "X-MT-OCR-Counts" not in result.headers


def test_schema_defaults_and_coordinates():
    req = OCRRequest(image_base64="x")
    assert req.source_lang == "ja" and req.reading_direction == "auto"
    assert req.skip_sfx and req.merge_boxes and req.include_bg_info and req.include_bg_patch
    fields = {
        "id": 0,
        "reading_order": 0,
        "confidence": 1,
        "text": "x",
        "orientation": "horizontal",
        "detected_lang": "en",
        "is_sfx_candidate": False,
    }
    for coordinates in ([0, 0, 1, 1.0], [0, 0, 0, 1], [0, 0, 2, 1001], [1, 2, 3]):
        with pytest.raises(ValidationError):
            Block(**fields, box_2d=coordinates)
    with pytest.raises(ValidationError):
        Block(**fields, box_2d=[1, 2, 3, 4], bg_type="solid", bg_patch_base64="xxx")
