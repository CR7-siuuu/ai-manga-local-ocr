import base64
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import updater
from app.config import Settings
from app.main import ModelManager, Pipeline, create_app
from benchmarks.generate_samples import SAMPLES, generate


@pytest.fixture(scope="session", autouse=True)
def prevent_live_update_checks():
    # A background exception alone would be caught by UpdateChecker.
    blocked = Mock(side_effect=AssertionError("Unexpected GitHub request"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(updater, "build_opener", blocked)
        yield
    blocked.assert_not_called()


@pytest.fixture(scope="session")
def client():
    settings = Settings(
        device_mode="cpu", models_dir=Settings.from_env().models_dir, check_updates=False
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture(scope="module", params=["offline", pytest.param("onnx", marks=pytest.mark.e2e)])
def api_client(request):
    if request.param == "onnx":
        yield request.getfixturevalue("client")
        return

    # Blank-page API tests exercise the real decoder, validation, lifecycle and routes
    # offline. Only the model cache and detector need substitutes.
    def ensure(manager):
        manager.progress = 1.0
        return {}

    def init(pipeline, settings, paths):
        pipeline.settings = settings
        pipeline.sessions = {}
        pipeline.detector = SimpleNamespace(detect=lambda rgb: [])

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ModelManager, "ensure", ensure)
        patch.setattr(Pipeline, "__init__", init)
        settings = Settings(device_mode="cpu", check_updates=False)
        with TestClient(create_app(settings)) as test_client:
            yield test_client


@pytest.fixture(scope="session")
def pages():
    manifest = SAMPLES / "ground_truth.json"
    if not manifest.exists():
        generate()
    samples = json.loads(manifest.read_text("utf-8"))
    assert len(samples) == 6
    for sample in samples:
        image = (SAMPLES / (sample["name"] + ".png")).read_bytes()
        sample["image_base64"] = base64.b64encode(image).decode()
    return samples
