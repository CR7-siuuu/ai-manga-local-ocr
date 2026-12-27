"""Loopback-only OpenAI-compatible requests and native Ollama model downloads."""

import asyncio
import json
import re
import socket
import sys
from contextlib import closing, contextmanager, suppress
from http.client import HTTPConnection, HTTPException, HTTPResponse
from threading import Event, Lock, Thread
from urllib.parse import urlsplit
from urllib.request import Request

from app.hardware import PULLABLE_MODELS, get_hardware_profile, recommend_llm_models

_OLLAMA_URL = "http://127.0.0.1:11434/v1"
_PROVIDERS = (
    ("ollama", "Ollama", _OLLAMA_URL),
    ("lmstudio", "LM Studio", "http://127.0.0.1:1234/v1"),
)
_MAX_RESPONSE = 16 * 1024 * 1024
_MAX_PULL_LINE = 64 * 1024


class InvalidLLMURL(ValueError):
    """An address outside the supported loopback URL grammar."""


class LLMOffline(Exception):
    """No usable HTTP response, including redirects."""


class PullForbidden(ValueError):
    """Automatic downloads are restricted to recommended Apache-2.0 tags."""


class PullBusy(RuntimeError):
    """Another model is already downloading."""


def normalize_loopback_llm_url(raw_url: str) -> str:
    """Validate the entire URL before parsing and pin localhost to numeric IPv4."""
    match = re.fullmatch(
        r"http://(?:127\.0\.0\.1|localhost)(?::([0-9]{1,5}))?((?:/[\w.~-]+)*/?)",
        raw_url,
        re.ASCII | re.IGNORECASE,
    )
    if not match:
        raise InvalidLLMURL
    port = int(match[1] or 80)
    path = match[2].rstrip("/")
    if not 1 <= port <= 65535 or any(part in (".", "..") for part in path.split("/")):
        raise InvalidLLMURL
    for suffix in ("/chat/completions", "/models"):
        if path.endswith(suffix):
            path = path.removesuffix(suffix)
            break
    authority = "127.0.0.1" if port == 80 else f"127.0.0.1:{port}"
    return f"http://{authority}{path or '/v1'}"


def _interrupt_read(sock: socket.socket) -> None:
    with suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)
    # A response makefile keeps the Windows handle alive even after close().
    # On other systems only use shutdown so a poll cannot race a reused fd.
    if sys.platform == "win32":
        with suppress(OSError):
            handle = sock.detach()
            if handle != -1:
                socket.close(handle)


class ChatCancellation:
    """Own only the socket of this request, even if a tab closes while connecting."""

    def __init__(self):
        self._lock = Lock()
        self._closed = False
        self._socket: socket.socket | None = None

    def attach(self, sock: socket.socket) -> None:
        with self._lock:
            if self._closed:
                raise LLMOffline
            self._socket = sock

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._closed

    def cancel(self) -> None:
        with self._lock:
            self._closed = True
            if self._socket is not None:
                _interrupt_read(self._socket)
                self._socket = None


@contextmanager
def _open_loopback(request: Request, timeout: float, cancel: ChatCancellation | None = None):
    """Open one urllib request directly, without proxies, redirects or retries."""
    # urllib's default HTTPHandler forces Connection: close, which can reset a
    # Windows loopback connection before the caller has read the response.
    port = urlsplit(request.full_url).port
    with closing(HTTPConnection("127.0.0.1", port, timeout=timeout)) as connection:
        if cancel is not None:
            connection.connect()
            cancel.attach(connection.sock)
        connection.request(
            request.get_method(), request.selector, request.data, dict(request.header_items())
        )
        with connection.getresponse() as response:
            yield response


def _request(
    base_url: str,
    api_key: str | None,
    timeout: float,
    payload: dict | None = None,
    cancel: ChatCancellation | None = None,
) -> tuple[int, object]:
    base = normalize_loopback_llm_url(base_url)
    # Never copy browser headers (especially Origin) or log request/response data.
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    endpoint = "/models"
    if payload is not None:
        endpoint = "/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = Request(base + endpoint, data=data, headers=headers)
    try:
        with _open_loopback(request, timeout=timeout, cancel=cancel) as response:
            status = response.status
            if 300 <= status < 400:
                raise LLMOffline
            raw = response.read(_MAX_RESPONSE + 1)
            if cancel is not None and cancel.cancelled:
                raise LLMOffline
            if len(raw) > _MAX_RESPONSE:
                raise LLMOffline
    except (OSError, HTTPException, ValueError):
        raise LLMOffline from None

    text = raw.decode("utf-8", errors="replace")
    try:
        body = json.loads(text)
        # Python accepts non-finite numbers and lone surrogate escapes. They
        # cannot be sent back as UTF-8 JSON without changing the response.
        json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError):
        body = text if payload is not None else None
    return status, body


def _model_ids(body: object) -> list[str]:
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        return []
    names = []
    for item in body["data"]:
        name = item.get("id") if isinstance(item, dict) else None
        if isinstance(name, str) and name.strip():
            names.append(name)
    return list(dict.fromkeys(names))


def list_models(base_url: str, api_key: str | None = None, timeout: float = 5) -> dict:
    status, body = _request(base_url, api_key, timeout)
    return {"status": status, "models": _model_ids(body), "body": body}


def chat(
    base_url: str, api_key: str | None, payload: dict, cancel: ChatCancellation | None = None
) -> dict:
    status, body = _request(base_url, api_key, 90, payload, cancel)
    return {"status": status, "body": body}


def _ollama_pull_target(base_url: str) -> int:
    target = urlsplit(normalize_loopback_llm_url(base_url))
    if target.path != "/v1":
        raise InvalidLLMURL
    return target.port or 80


class _PullJob:
    """Each worker owns its snapshot, even if a new pull starts after cancellation."""

    def __init__(self, model: str | None = None):
        self.snapshot = {
            "state": "idle" if model is None else "pulling",
            "model": model,
            "status": "",
            "completed": 0,
            "total": 0,
            "progress": 0.0,
            "error": None,
        }
        self.cancel_event = Event()
        self.connection: HTTPConnection | None = None
        self.sock: socket.socket | None = None

    def close(self, response: HTTPResponse | None):
        with _pull_lock:
            connection = self.connection
            self.connection = self.sock = None
        if response is not None:
            with suppress(OSError):
                response.close()
        if connection is not None:
            with suppress(OSError):
                connection.close()


_pull_lock = Lock()
_pull_job = _PullJob()


def get_pull_status() -> dict:
    with _pull_lock:
        return _pull_job.snapshot.copy()


def start_pull(model: str, base_url: str = _OLLAMA_URL) -> dict:
    global _pull_job
    if model not in PULLABLE_MODELS:
        raise PullForbidden
    port = _ollama_pull_target(base_url)

    # Reserve before doing I/O, but leave status and cancellation responsive.
    with _pull_lock:
        previous = _pull_job
        if previous.snapshot["state"] == "pulling":
            if previous.snapshot["model"] == model:
                return previous.snapshot.copy()
            raise PullBusy
        job = _pull_job = _PullJob(model)

    response = None
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        job.connection = conn
        # Connect separately so a cancellation during connect can't send a late POST.
        conn.connect()
        with _pull_lock:
            if job.cancel_event.is_set():
                raise LLMOffline
            # getresponse() detaches the socket for HTTP/1.0 and Connection: close.
            job.sock = conn.sock
        conn.request(
            "POST",
            "/api/pull",
            json.dumps({"model": model, "stream": True}).encode("utf-8"),
            {
                "Accept": "application/x-ndjson, application/json",
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            raise LLMOffline
        with _pull_lock:
            if job.cancel_event.is_set():
                raise LLMOffline
            if job.sock is not None:
                job.sock.settimeout(120)
            Thread(target=_consume_pull, args=(job, response), daemon=True).start()
            return job.snapshot.copy()
    except (LLMOffline, OSError, HTTPException, ValueError, RuntimeError):
        job.close(response)
        with _pull_lock:
            if job.cancel_event.is_set():
                return job.snapshot.copy()
            _pull_job = previous
        raise LLMOffline from None


def _update_pull_progress(snapshot: dict, obj: dict, layers: dict[str, tuple[int, int]]):
    completed, total = obj.get("completed"), obj.get("total")
    if type(total) is not int or total <= 0 or type(completed) is not int or completed < 0:
        return
    completed = min(completed, total)
    digest = obj.get("digest")
    if digest is not None:
        if not isinstance(digest, str) or not digest:
            return
        previous = layers.get(digest)
        if previous and previous[1] == total:
            completed = max(completed, previous[0])
        layers[digest] = (completed, total)
        completed = sum(done for done, _ in layers.values())
        total = sum(size for _, size in layers.values())
    snapshot.update(completed=completed, total=total, progress=round(completed / total, 4))


def _pull_text(value: object, limit: int) -> str:
    # JSON escapes can contain lone surrogates that FastAPI can't return as UTF-8.
    return str(value)[:limit].encode("utf-8", "replace").decode("utf-8")


def _consume_pull(job: _PullJob, response: HTTPResponse):
    layers: dict[str, tuple[int, int]] = {}
    error = "Download stream ended unexpectedly."
    try:
        while not job.cancel_event.is_set():
            line = response.readline(_MAX_PULL_LINE + 1)
            if not line:
                break
            if len(line) > _MAX_PULL_LINE:
                raise ValueError
            if not line.strip():
                continue
            obj = json.loads(line.decode("utf-8"))
            if not isinstance(obj, dict):
                raise TypeError
            if obj.get("error"):
                error = _pull_text(obj["error"], 300)
                break
            status = _pull_text(obj.get("status", ""), 120)
            with _pull_lock:
                if job.cancel_event.is_set():
                    break
                job.snapshot["status"] = status
                _update_pull_progress(job.snapshot, obj, layers)
                if status == "success":
                    job.snapshot.update(state="completed", progress=1.0, error=None)
                    break
    except TimeoutError:
        error = "Download stream timed out."
    except (OSError, HTTPException):
        error = "Download stream ended unexpectedly."
    except (ValueError, TypeError, RecursionError):
        error = "Invalid download stream."
    finally:
        job.close(response)
        with _pull_lock:
            if job.snapshot["state"] == "pulling":
                job.snapshot.update(state="error", error=error)


def cancel_pull() -> dict:
    with _pull_lock:
        job = _pull_job
        if job.snapshot["state"] == "pulling":
            job.cancel_event.set()
            job.snapshot.update(state="cancelled", error=None)
            if job.sock is not None:
                _interrupt_read(job.sock)
        return job.snapshot.copy()


def _probe(kind: str, name: str, base_url: str) -> dict:
    provider = {"kind": kind, "name": name, "base_url": base_url, "online": False, "models": []}
    try:
        result = list_models(base_url, timeout=1.5)
    except LLMOffline:
        return provider
    body = result["body"]
    if result["status"] == 200 and isinstance(body, dict) and isinstance(body.get("data"), list):
        provider.update(online=True, models=result["models"])
    return provider


async def discover(base_url: str | None = None) -> dict:
    providers = list(_PROVIDERS)
    if base_url is not None:
        base = normalize_loopback_llm_url(base_url)
        if all(base != url for _, _, url in providers):
            providers.append(("custom", "OpenAI-compatible", base))
    hardware, *results = await asyncio.gather(
        asyncio.to_thread(get_hardware_profile),
        *(asyncio.to_thread(_probe, *provider) for provider in providers),
    )
    return {
        "hardware": hardware,
        "recommendations": recommend_llm_models(hardware),
        "providers": results,
        "ollama_url": "https://ollama.com/download",
        "lmstudio_url": "https://lmstudio.ai",
        "pull_supported": True,
        "pull": get_pull_status(),
    }
