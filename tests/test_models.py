import hashlib
import io

import numpy as np
import pytest

from app import model_manager
from app.config import Settings
from app.model_manager import Asset, ModelManager
from app.ocr import runtime


def tiny_manager(tmp_path):
    manager = ModelManager(Settings(models_dir=tmp_path))
    asset = Asset("test/file.txt", 4, hashlib.sha256(b"good").hexdigest())
    manager.assets = {"test": asset}
    manager.paths = {"test": tmp_path / "file.txt"}
    manager.total = asset.size
    return manager


def test_atomic_integrity_and_offline_hit(tmp_path, monkeypatch):
    mgr = tiny_manager(tmp_path)
    cache = mgr.paths["test"]
    cache.write_bytes(b"oops")
    monkeypatch.setattr(model_manager, "urlopen", lambda *a, **kw: io.BytesIO(b"evil"))
    monkeypatch.setattr(mgr.cancelled, "wait", lambda _: False)
    with pytest.raises(OSError, match="Integrity"):
        mgr.ensure()
    assert cache.read_bytes() == b"oops" and not mgr.ready and not list(tmp_path.glob("*.part"))
    monkeypatch.setattr(model_manager, "urlopen", lambda *a, **kw: io.BytesIO(b"good"))
    assert mgr.ensure()["test"].read_bytes() == b"good"
    assert mgr.ready and mgr.progress == 1
    monkeypatch.setattr(model_manager, "urlopen", lambda *a, **kw: pytest.fail("network call"))
    assert tiny_manager(tmp_path).ensure()["test"] == cache


def test_interrupted_download_keeps_cache(tmp_path, monkeypatch):
    mgr = tiny_manager(tmp_path)
    path = mgr.paths["test"]
    path.write_bytes(b"old")

    def cancel(*args, **kwargs):
        mgr.cancelled.set()
        return io.BytesIO(b"good")

    monkeypatch.setattr(model_manager, "urlopen", cancel)
    with pytest.raises(model_manager.DownloadCancelled):
        mgr.ensure()
    assert path.read_bytes() == b"old" and not list(tmp_path.glob("*.part"))


@pytest.fixture
def detector(client):
    async def ready():
        await client.app.state.loading
        return client.app.state.pipeline.sessions["detector"]

    return client.portal.call(ready)


@pytest.mark.e2e
def test_provider_absent_uses_real_cpu_graph(detector, monkeypatch, caplog):
    path = detector.path
    monkeypatch.setattr(runtime.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert runtime.auto_device("detector") == "cpu"
    session = runtime.Session("detector", path, "directml")
    assert session.device == "cpu" and "falling back" in caplog.text
    result = session.run({session.inputs[0].name: np.zeros((1, 3, 64, 64), np.float32)})
    assert result.shape == (1, 1, 64, 64)


@pytest.mark.e2e
def test_run_failure_retries_only_one_graph(detector, monkeypatch, caplog):
    session = runtime.Session("test", detector.path, "cpu")
    session.device = "directml"
    prior_engine = detector.engine

    def fail(*args, **kwargs):
        raise RuntimeError("simulated provider failure")

    monkeypatch.setattr(session.engine, "run", fail)
    output = session.run({session.inputs[0].name: np.ones((1, 3, 64, 64), np.float32)})
    assert output.shape == (1, 1, 64, 64)
    assert session.device == "cpu" and session.fallback == "simulated provider failure"
    assert "CPUExecutionProvider" in caplog.text and detector.engine is prior_engine
