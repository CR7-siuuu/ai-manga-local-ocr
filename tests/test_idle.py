import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.schemas import OCRResponse


def test_idle_unloads_and_resumes_without_download(monkeypatch):
    calls = []
    entered, resume = Event(), Event()

    class Pipeline:
        device = "cpu"

        def __init__(self, cfg, paths):
            calls.append("load")

        def run(self, request):
            entered.set()
            assert resume.wait(5)
            return OCRResponse(blocks=[], elapsed_ms=1)

    def ensure(manager):
        calls.append("verify")
        return {}

    monkeypatch.setattr(main.ModelManager, "ensure", ensure)
    monkeypatch.setattr(main, "Pipeline", Pipeline)
    app = main.create_app(Settings(device_mode="cpu", check_updates=False), idle_seconds=0.15)
    with TestClient(app) as client:

        def health():
            return client.get("/health").json()

        def ocr():
            return client.post("/ocr", json={"image_base64": "x"}).status_code

        deadline = time.monotonic() + 5
        while not health()["models_ready"]:
            assert time.monotonic() < deadline
        assert not health()["models_loaded"] and calls == ["verify"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            one = pool.submit(ocr)
            assert entered.wait(3)
            two = pool.submit(ocr)
            time.sleep(0.2)
            assert health()["models_loaded"]
            resume.set()
            assert one.result() == two.result() == 200
        deadline = time.monotonic() + 4
        while health()["models_loaded"]:
            assert time.monotonic() < deadline
            time.sleep(0.03)
        assert health()["models_ready"] and calls == ["verify", "load"]
        assert ocr() == 200
        assert calls == ["verify", "load", "load"]
    assert app.state.pipeline is None and app.state.idle_timer.cancelled()


def test_lazy_init_error_is_not_reported_as_ready(monkeypatch):
    def fail(cfg, paths):
        raise RuntimeError("failed to load")

    monkeypatch.setattr(main.ModelManager, "ensure", lambda _: {})
    monkeypatch.setattr(main, "Pipeline", fail)
    with TestClient(main.create_app(Settings(check_updates=False), idle_seconds=1)) as client:
        assert client.post("/ocr", json={"image_base64": "x"}).status_code == 503
        health = client.get("/health").json()
        assert health["status"] == "error"
        assert not health["models_ready"] and not health["models_loaded"]


def test_isolated_worker_can_recover_from_unexpected_exit(monkeypatch):
    closed = []

    class Worker:
        device = "cpu"

        def __init__(self, cfg, paths):
            pass

        def run(self, payload, diagnostics):
            if not closed:
                raise main.BrokenProcessPool("worker stopped")
            assert diagnostics
            return OCRResponse(blocks=[], elapsed_ms=2), "detected=0,groups=0,recognized=0,sfx=0"

        def close(self):
            closed.append(self)

    monkeypatch.setattr(main.ModelManager, "ensure", lambda _: {})
    monkeypatch.setattr(main, "DesktopWorker", Worker)
    monkeypatch.setattr("app.ocr.worker.DesktopWorker", Worker)
    app = main.create_app(Settings(check_updates=False), idle_seconds=30, isolated=True)
    with TestClient(app) as client:
        request = {"image_base64": "x"}
        assert client.post("/ocr", json=request).status_code == 503
        assert len(closed) == 1 and not client.get("/health").json()["models_loaded"]
        second = client.post("/ocr?diagnostics=1", json=request)
        assert second.status_code == 200
        assert second.headers["X-MT-OCR-Counts"] == "detected=0,groups=0,recognized=0,sfx=0"
    assert len(closed) == 2
