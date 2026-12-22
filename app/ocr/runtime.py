"""ONNX Runtime sessions with independent, permanent DirectML failover."""

import logging
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import onnxruntime as ort

from app.config import Device

log = logging.getLogger(__name__)
PROVIDERS = {"directml": "DmlExecutionProvider", "cpu": "CPUExecutionProvider"}
AUTO_DIRECTML = frozenset({"detector", "encoder", "ko", "zh-CN"})


def available_providers() -> list[str]:
    available = ort.get_available_providers()
    return [key for key, name in PROVIDERS.items() if name in available]


def auto_device(name: str) -> str:
    # The decoder's changing sequence length and some dynamic-width recognizers
    # cost more on DirectML on the reference Windows benchmark.
    if name in AUTO_DIRECTML and "directml" in available_providers():
        return "directml"
    return "cpu"


class Session:
    """One lock per graph. DirectML does not support concurrent Run calls."""

    def __init__(self, name: str, path: Path, device: Device, profile_dir: Path | None = None):
        self.name = name
        self.path = path
        self.device = auto_device(name) if device == "auto" else device
        self.fallback = None
        self.runs = 0
        self.elapsed_ms = 0.0
        self.profile_dir = profile_dir
        self._lock = Lock()
        try:
            self.engine = self._load()
        except Exception as error:
            if self.device != "directml":
                raise
            self._fallback(error)
        self.inputs = self.engine.get_inputs()
        self.outputs = self.engine.get_outputs()
        log.info("%s: %s", name, self.device)

    def _load(self):
        provider = PROVIDERS[self.device]
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"{provider} unavailable")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if self.profile_dir:
            options.enable_profiling = True
            options.profile_file_prefix = str(self.profile_dir / self.name)
        if self.device == "directml":
            options.enable_mem_pattern = False
        providers = [provider]
        if self.device != "cpu":
            providers.append(PROVIDERS["cpu"])
        session = ort.InferenceSession(str(self.path), sess_options=options, providers=providers)
        session.disable_fallback()  # Handle failures explicitly and expose them in the report.
        if provider not in session.get_providers():
            raise RuntimeError(f"Runtime did not activate {provider}")
        return session

    def _fallback(self, error: Exception):
        self.fallback = str(error)
        log.warning(
            "%s: DirectML failed, falling back to CPUExecutionProvider: %s", self.name, error
        )
        self.device = "cpu"
        self.engine = self._load()

    def run(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        with self._lock:
            self.runs += 1
            start = perf_counter()
            names = [self.outputs[0].name]
            if self.device == "directml":
                try:
                    result = self.engine.run(names, feeds)[0]
                    if not np.isfinite(result).all():
                        raise RuntimeError("Non-finite DirectML result")
                except Exception as error:  # noqa: BLE001 - ORT exposes unrelated exception types
                    self._fallback(error)
                    result = self.engine.run(names, feeds)[0]
            else:
                result = self.engine.run(names, feeds)[0]
            self.elapsed_ms += (perf_counter() - start) * 1000
            return result
