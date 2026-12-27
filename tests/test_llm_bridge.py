import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import BadStatusLine, HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import llm_bridge as bridge
from app.config import OFFICIAL_ID, Settings
from app.main import CLIENT, configure_logging, create_app

ORIGIN = "chrome-extension://" + OFFICIAL_ID
EXTENSION = {"Origin": ORIGIN, "X-MT-Client": CLIENT}
OLLAMA = "http://127.0.0.1:11434/v1"
STUDIO = "http://127.0.0.1:1234/v1"
MODEL = "gemma4:12b"
PULL_MODEL = "qwen3.5:9b"
PROMPT = "private test message こんにちは"
KEY = "private-test-key"
PAYLOAD = {
    "model": MODEL,
    "messages": [{"role": "user", "content": PROMPT}],
    "response_format": {"type": "json_object"},
    "stream": False,
}
ANSWER = {"choices": [{"message": {"content": "<think>test</think>안녕하세요"}}]}
CATALOG = {"data": [{"id": MODEL}, {"id": "other"}, {"id": MODEL}, {}, None, {"id": ""}]}


@pytest.fixture(autouse=True)
def isolated_pull(monkeypatch):
    monkeypatch.setattr(bridge, "_pull_job", bridge._PullJob())
    yield
    bridge.cancel_pull()


@pytest.fixture
def client():
    settings = Settings(skip_model_init=True, allow_dev_extensions=False)
    with TestClient(create_app(settings)) as http:
        yield http


@pytest.fixture
def upstream():
    """An actual TCP server that enforces an even stricter Origin policy than Ollama."""
    state = SimpleNamespace(requests=[], status=200, raw=None, on_pull=None, on_chat=None)

    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            headers = {k.lower(): v for k, v in self.headers.items()}
            content = self.rfile.read(int(headers.get("content-length", 0)))
            state.requests.append((self.command, self.path, headers, content))
            if self.path == "/v1/chat/completions" and state.on_chat:
                state.on_chat(self)
                return
            if self.path == "/api/pull" and state.on_pull:
                state.on_pull(self)
                return
            status = 403 if "origin" in headers else state.status
            if self.path == "/redirect-target":
                status = 200
            body = state.raw
            if body is None:
                body = json.dumps(CATALOG if self.command == "GET" else ANSWER).encode()
            self.send_response(status)
            if 300 <= status < 400:
                self.send_header("Location", state.url + "/redirect-target")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = respond

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        state.port = http.server_port
        state.url = f"http://127.0.0.1:{state.port}"
        worker = threading.Thread(target=http.serve_forever, args=(0.02,))
        worker.start()
        try:
            yield state
        finally:
            http.shutdown()
            worker.join()


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://localhost", "http://127.0.0.1/v1"),
        ("http://127.0.0.1/", "http://127.0.0.1/v1"),
        ("HTTP://LOCALHOST:11434/v1/models/", OLLAMA),
        ("http://localhost:1234/chat/completions", STUDIO),
        (OLLAMA + "/chat/completions/", OLLAMA),
        ("http://localhost:80/models", "http://127.0.0.1/v1"),
        ("http://localhost:65535/api/v1.0/", "http://127.0.0.1:65535/api/v1.0"),
        ("http://127.0.0.1:1/prefix/v1/models", "http://127.0.0.1:1/prefix/v1"),
    ],
)
def test_normalize(url, expected):
    assert bridge.normalize_loopback_llm_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "//localhost/v1",
        "https://api.openai.com/v1",
        "https://127.0.0.1:11434/v1",
        "http://192.168.1.5:11434/v1",
        "http://169.254.169.254/latest",
        "file:///localhost/models",
        "http://user:pass@127.0.0.1:11434/v1",
        "http://@localhost/v1",
        "http://localhost@other.example/v1",
        "http://localhost.example/v1",
        "http://localhost./v1",
        "http://localhost:0/v1",
        "http://localhost:65536/v1",
        "http://localhost:-1/v1",
        "http://localhost:/v1",
        "http://localhost:123４/v1",
        "http://localhost:1234:80/",
        "http://127.0.0.2/",
        "http://127.1/",
        "http://2130706433/",
        "http://[::1]:1234/v1",
        "http://[::ffff:127.0.0.1]/",
        "http://127.0.0.1%2f@other.example",
        "http://localhost\\@other.example/v1",
        "http://localhost//other.example/v1",
        "http://localhost/v1/../private",
        "http://localhost/%2e%2e/private",
        "http://localhost/v1?q=hello",
        "http://localhost/v1#fragment",
        "http://local\nhost/v1",
        "http://localhost/v1\r\nOrigin: evil",
    ],
)
def test_reject_ambiguous_external_or_non_http_urls(url):
    with pytest.raises(ValueError):
        bridge.normalize_loopback_llm_url(url)


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/llm/discover"),
        ("POST", "/llm/models"),
        ("POST", "/llm/chat"),
        ("GET", "/llm/pull"),
        ("POST", "/llm/pull"),
        ("POST", "/llm/pull/cancel"),
    ],
)
def test_extension_middleware_before_parsing(client, method, path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Rejected calls must not reach the network")

    monkeypatch.setattr(bridge, "HTTPConnection", unexpected)
    for headers in [
        {"Origin": "https://evil.example", "X-MT-Client": CLIENT},
        {"Origin": "chrome-extension://" + "a" * 32, "X-MT-Client": CLIENT},
        [("Origin", ORIGIN), ("Origin", ORIGIN), ("X-MT-Client", CLIENT)],
    ]:
        denied = client.request(method, path, headers=headers, content=b"not json")
        assert denied.status_code == 403 and "access-control-allow-origin" not in denied.headers
        assert client.options(path, headers=headers).status_code == 403
    preflight = client.options(
        path,
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "content-type,x-mt-client",
        },
    )
    assert preflight.status_code == 204
    assert preflight.headers["access-control-allow-origin"] == ORIGIN
    assert "X-MT-Client" in preflight.headers["access-control-allow-headers"]
    if method == "POST":
        for headers in [
            {"Origin": ORIGIN},
            {"Origin": ORIGIN, "X-MT-Client": "wrong"},
            [("Origin", ORIGIN), ("X-MT-Client", CLIENT), ("X-MT-Client", CLIENT)],
        ]:
            assert client.post(path, headers=headers, content=b"not json").status_code == 403


def test_reject_bad_base_url_before_any_probe(client, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Validation must precede network access")

    monkeypatch.setattr(bridge, "_open_loopback", unexpected)
    request = {"base_url": "http://user:password@127.0.0.1/v1"}
    for result in (
        client.get("/llm/discover", params=request),
        client.post("/llm/models", json=request),
        client.post("/llm/chat", json={**request, "payload": PAYLOAD}),
    ):
        assert result.status_code == 400
        assert result.json()["code"] == "LOCAL_LLM_INVALID_URL"
        assert result.json()["detail"] and "password" not in result.text


@pytest.mark.parametrize("http_version", ["HTTP/1.0", "HTTP/1.1"])
def test_strict_origin_server_accepts_both_proxied_requests(
    client, upstream, monkeypatch, caplog, http_version
):
    monkeypatch.setattr(BaseHTTPRequestHandler, "protocol_version", http_version)
    caplog.set_level(logging.DEBUG)
    direct = HTTPConnection("127.0.0.1", upstream.port, timeout=3)
    try:
        for method, path in (("GET", "/v1/models"), ("POST", "/v1/chat/completions")):
            direct.request(method, path, headers=EXTENSION)
            response = direct.getresponse()
            response.read()
            assert response.status == 403
    finally:
        direct.close()
    upstream.requests.clear()
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    headers = {**EXTENSION, "Cookie": "secret=browser", "Authorization": "Bearer browser"}
    params = {"base_url": f"http://localhost:{upstream.port}/v1/models", "api_key": KEY}
    models = client.post("/llm/models", headers=headers, json=params)
    chat = client.post("/llm/chat", headers=headers, json={**params, "payload": PAYLOAD})
    for result in (models, chat):
        assert result.status_code == 200
        assert result.headers["access-control-allow-origin"] == ORIGIN
        assert result.headers["content-type"] == "application/json; charset=utf-8"
    assert models.json() == {"status": 200, "models": [MODEL, "other"], "body": CATALOG}
    assert chat.json() == {"status": 200, "body": ANSWER}
    get, post = upstream.requests
    assert get[:2] == ("GET", "/v1/models") and get[3] == b""
    assert post[:2] == ("POST", "/v1/chat/completions") and json.loads(post[3]) == PAYLOAD
    assert post[2]["content-type"] == "application/json"
    for _, _, sent, _ in upstream.requests:
        assert sent["authorization"] == f"Bearer {KEY}"
        assert sent.get("connection", "").lower() != "close"
        assert not {"origin", "cookie", "x-mt-client", "referer"} & sent.keys()
    assert KEY not in caplog.text and PROMPT not in caplog.text


@pytest.mark.parametrize("status", [400, 401, 422, 500])
def test_keep_upstream_status_json_and_raw_errors(client, upstream, status):
    upstream.status = status
    params = {"base_url": upstream.url, "api_key": None}
    error = {"error": {"message": "unsupported response_format"}}
    upstream.raw = json.dumps(error).encode()
    result = client.post("/llm/chat", json={**params, "payload": PAYLOAD})
    assert result.status_code == 200 and result.json() == {"status": status, "body": error}
    upstream.raw = b"plain error"
    assert client.post("/llm/chat", json={**params, "payload": {}}).json() == {
        "status": status,
        "body": "plain error",
    }
    assert client.post("/llm/models", json=params).json() == {
        "status": status,
        "models": [],
        "body": None,
    }
    assert all("authorization" not in row[2] for row in upstream.requests)
    assert upstream.requests[1][0] == "POST"


@pytest.mark.parametrize("status", [301, 302, 303, 304, 307, 308])
def test_never_follow_redirect_even_to_loopback(client, upstream, status, monkeypatch):
    upstream.status = status
    params = {"base_url": upstream.url, "api_key": KEY}
    for response in (
        client.post("/llm/models", headers=EXTENSION, json=params),
        client.post("/llm/chat", headers=EXTENSION, json={**params, "payload": PAYLOAD}),
    ):
        assert response.status_code == 502 and response.json()["code"] == "LOCAL_LLM_OFFLINE"
        assert "redirect" in response.json()["detail"].lower()
    monkeypatch.setattr(bridge, "_PROVIDERS", ())
    discovery = client.get("/llm/discover", params={"base_url": upstream.url})
    assert discovery.json()["providers"][0]["online"] is False
    assert [row[1] for row in upstream.requests] == [
        "/v1/models",
        "/v1/chat/completions",
        "/v1/models",
    ]


def test_discovery_parallel_probes_timeout_and_deduplication(client, monkeypatch):
    barrier = threading.Barrier(3, timeout=5)
    calls = []
    custom = "http://127.0.0.1:9876/proxy/v1"

    def probe(base_url, api_key=None, timeout=5):
        calls.append((base_url, api_key, timeout))
        barrier.wait()
        if base_url == STUDIO:
            raise bridge.LLMOffline
        data = [] if base_url == custom else [{"id": MODEL}]
        return {"status": 200, "models": [d["id"] for d in data], "body": {"data": data}}

    monkeypatch.setattr(bridge, "list_models", probe)
    result = client.get(
        "/llm/discover",
        params={"base_url": custom + "/chat/completions"},
        headers={"Origin": ORIGIN},
    )
    assert result.status_code == 200 and result.headers["access-control-allow-origin"] == ORIGIN
    assert sorted(calls) == sorted((base, None, 1.5) for base in (OLLAMA, STUDIO, custom))
    data = result.json()
    assert data["ollama_url"] == "https://ollama.com/download"
    assert data["lmstudio_url"] == "https://lmstudio.ai"
    assert data["hardware"] == bridge.get_hardware_profile()
    assert data["recommendations"] == bridge.recommend_llm_models(data["hardware"])
    for model in data["recommendations"]["models"]:
        assert all(model[key].strip() for key in ("profile_key", "pros", "cons"))
    providers = data["providers"]
    assert [p["kind"] for p in providers] == ["ollama", "lmstudio", "custom"]
    assert [p["base_url"] for p in providers] == [OLLAMA, STUDIO, custom]
    assert [p["online"] for p in providers] == [True, False, True]
    assert [p["models"] for p in providers] == [[MODEL], [], []]
    calls.clear()
    barrier = threading.Barrier(2, timeout=5)
    duplicate = client.get("/llm/discover", params={"base_url": "http://localhost:11434/v1/models"})
    assert duplicate.json()["providers"] == providers[:2]
    assert len(calls) == 2


def test_discover_live_and_empty_catalog(client, upstream, monkeypatch):
    monkeypatch.setattr(bridge, "_PROVIDERS", (("ollama", "Ollama", upstream.url + "/v1"),))
    for raw, online, models in (
        (None, True, [MODEL, "other"]),
        (b'{"data":[]}', True, []),
        (b"not a model server", False, []),
    ):
        upstream.raw = raw
        result = client.get("/llm/discover", headers={"Origin": ORIGIN})
        (provider,) = result.json()["providers"]
        assert provider["online"] is online and provider["models"] == models
        method, path, headers, _ = upstream.requests[-1]
        assert (method, path) == ("GET", "/v1/models")
        assert "origin" not in headers and "authorization" not in headers


def _wait_for_pull(client, **expected):
    deadline = time.monotonic() + 3
    while True:
        result = client.get("/llm/pull", headers={"Origin": ORIGIN})
        assert result.status_code == 200 and result.headers["access-control-allow-origin"] == ORIGIN
        snapshot = result.json()
        if expected.items() <= snapshot.items():
            return snapshot
        if time.monotonic() >= deadline:
            pytest.fail(f"Expected {expected}, last pull snapshot was {snapshot}")
        time.sleep(0.01)


@pytest.fixture
def pull_stream(upstream, monkeypatch):
    """Control each NDJSON write and observe the client's TCP shutdown independently."""
    stream = SimpleNamespace(
        chunked=True,
        hold_headers=False,
        accepted=threading.Event(),
        disconnected=threading.Event(),
        release=threading.Event(),
        params={"base_url": f"http://localhost:{upstream.port}/v1", "model": PULL_MODEL},
    )

    consume = bridge._consume_pull

    def observe_consumer(job, response):
        stream.consumer = threading.current_thread()
        consume(job, response)

    monkeypatch.setattr(bridge, "_consume_pull", observe_consumer)

    def respond(handler):
        stream.peer = handler.connection
        stream.peer.settimeout(10)
        stream.accepted.set()
        if not stream.hold_headers:
            handler.protocol_version = "HTTP/1.1" if stream.chunked else "HTTP/1.0"
            handler.send_response(200)
            handler.send_header("Content-Type", "application/x-ndjson")
            if stream.chunked:
                handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
        try:
            if not stream.peer.recv(1):
                stream.disconnected.set()
        except ConnectionError:
            stream.disconnected.set()
        # Leave the server's write side open. The reader must exit on local cancellation.
        stream.release.wait(5)

    def send(*rows):
        data = b"\n" + b"".join(json.dumps(row).encode() + b"\n" for row in rows)
        if stream.chunked:
            data = f"{len(data):x}\r\n".encode() + data + b"\r\n"
        stream.peer.sendall(data)

    upstream.on_pull = respond
    stream.send = send
    yield stream
    stream.release.set()


def test_idle_pull_is_a_copy_and_cancel_is_a_noop(client, monkeypatch):
    idle = {
        "state": "idle",
        "model": None,
        "status": "",
        "completed": 0,
        "total": 0,
        "progress": 0.0,
        "error": None,
    }
    bridge.get_pull_status()["state"] = "edited"
    assert client.get("/llm/pull", headers={"Origin": ORIGIN}).json() == idle
    result = client.post("/llm/pull/cancel", headers=EXTENSION)
    assert result.status_code == 200 and result.headers["access-control-allow-origin"] == ORIGIN
    assert result.json() == idle
    monkeypatch.setattr(bridge, "_PROVIDERS", ())
    discovery = client.get("/llm/discover", headers=EXTENSION).json()
    assert discovery["pull_supported"] is True and discovery["pull"] == idle


def test_pull_validation_precedes_network_access(client, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid pull request opened a connection")

    monkeypatch.setattr(bridge, "HTTPConnection", unexpected)
    for model in (
        "translategemma:4b",
        "translategemma:12b",
        "translategemma:27b",
        "gemma3:4b",
        "gemma3:12b",
        "gemma3:27b",
        "qwen2.5:3b",
        "qwen2.5:7b",
        "qwen2.5:14b",
        "qwen3:8b",
        "qwen3:14b",
        "unknown:latest",
        f"{PULL_MODEL}; whoami",
        f"{PULL_MODEL}\n",
        PULL_MODEL.upper(),
        f"other/{PULL_MODEL}",
    ):
        with pytest.raises(bridge.PullForbidden):
            bridge.start_pull(model)
        result = client.post("/llm/pull", headers=EXTENSION, json={"model": model})
        assert result.status_code == 400
        assert result.json() == {
            "detail": "Only recommended Apache-2.0 models can be pulled automatically.",
            "code": "LOCAL_LLM_PULL_FORBIDDEN",
        }
    with pytest.raises(bridge.PullForbidden):
        bridge.start_pull("gemma3:4b", "https://example.org/v1")
    for url in (
        "https://example.org/v1",
        "http://192.168.1.1/v1",
        "http://localhost.evil/v1",
        "http://localhost/proxy/v1",
        OLLAMA + "/extra",
        "http://127.0.0.1/api/pull",
        "http://localhost/proxy/v1/models",
        "http://user@localhost/v1",
    ):
        result = client.post(
            "/llm/pull", headers=EXTENSION, json={"model": PULL_MODEL, "base_url": url}
        )
        assert result.status_code == 400 and result.json()["code"] == "LOCAL_LLM_INVALID_URL"
    for params in (
        {},
        {"model": ""},
        {"model": "a" * 129},
        {"model": 7},
        {"model": PULL_MODEL, "api_key": KEY},
        {"model": PULL_MODEL, "base_url": None},
    ):
        assert client.post("/llm/pull", headers=EXTENSION, json=params).status_code == 422
    assert bridge.get_pull_status()["state"] == "idle"
    assert bridge._ollama_pull_target("http://localhost") == 80
    assert bridge._ollama_pull_target(OLLAMA + "/models/") == 11434


@pytest.mark.parametrize("status", [201, 204, 301, 302, 303, 304, 307, 308, 400, 404, 500])
def test_pull_requires_200_and_releases_reservation(client, upstream, status):
    params = {"model": PULL_MODEL, "base_url": upstream.url}
    upstream.status = status
    upstream.raw = b'{"status":"success"}\n'
    before = bridge.get_pull_status()
    result = client.post("/llm/pull", headers=EXTENSION, json=params)
    assert result.status_code == 502 and result.json()["code"] == "LOCAL_LLM_OFFLINE"
    assert [row[1] for row in upstream.requests] == ["/api/pull"]
    assert bridge.get_pull_status() == before
    upstream.status = 200
    assert client.post("/llm/pull", headers=EXTENSION, json=params).json()["state"] == "pulling"
    _wait_for_pull(client, state="completed", progress=1.0)
    assert len(upstream.requests) == 2


def test_pull_timeouts_and_http_failures(client, monkeypatch):
    conn = Mock()
    connect = Mock(return_value=conn)
    monkeypatch.setattr(bridge, "HTTPConnection", connect)
    for failure in (TimeoutError(KEY), BadStatusLine(KEY), ConnectionRefusedError(KEY)):
        conn.getresponse.side_effect = failure
        result = client.post("/llm/pull", headers=EXTENSION, json={"model": PULL_MODEL})
        assert result.status_code == 502 and result.json()["code"] == "LOCAL_LLM_OFFLINE"
        assert KEY not in result.text and bridge.get_pull_status()["state"] == "idle"
        connect.assert_called_with("127.0.0.1", 11434, timeout=5)
        conn.close.assert_called_once()
        conn.reset_mock()
    conn.getresponse.side_effect = None
    response = conn.getresponse.return_value
    response.status = 200
    response.readline.side_effect = TimeoutError(KEY)
    assert bridge.start_pull(PULL_MODEL)["state"] == "pulling"
    failed = _wait_for_pull(client, state="error")
    assert "timed out" in failed["error"] and KEY not in failed["error"]
    conn.sock.settimeout.assert_called_once_with(120)
    response.readline.assert_called_once_with(64 * 1024 + 1)
    response.close.assert_called_once()
    conn.close.assert_called_once()


def test_cancel_during_connect_prevents_late_post(monkeypatch):
    connecting, release = threading.Event(), threading.Event()

    def connect():
        connecting.set()
        assert release.wait(3)

    conn = Mock()
    conn.connect.side_effect = connect
    monkeypatch.setattr(bridge, "HTTPConnection", Mock(return_value=conn))
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(bridge.start_pull, PULL_MODEL)
        assert connecting.wait(2)
        cancelled = bridge.cancel_pull()
        release.set()
        assert first.result(timeout=2) == cancelled
    assert cancelled["state"] == "cancelled"
    conn.request.assert_not_called()
    conn.close.assert_called_once()


def test_streaming_pull_progress_and_single_job(client, upstream, pull_stream, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.setattr(bridge, "_PROVIDERS", (("ollama", "Ollama", upstream.url + "/v1"),))
    headers = {
        **EXTENSION,
        "Cookie": "secret=browser",
        "Authorization": "Bearer browser",
        "Referer": "https://example.org/",
    }
    params = pull_stream.params
    result = client.post("/llm/pull", headers=headers, json=params)
    assert result.status_code == 200 and result.headers["access-control-allow-origin"] == ORIGIN
    assert result.json() == {
        "state": "pulling",
        "model": PULL_MODEL,
        "status": "",
        "completed": 0,
        "total": 0,
        "progress": 0.0,
        "error": None,
    }
    (request,) = upstream.requests
    method, path, sent, body = request
    assert (method, path) == ("POST", "/api/pull")
    assert sent["host"] == f"127.0.0.1:{upstream.port}"
    assert sent["accept"] == "application/x-ndjson, application/json"
    assert sent["content-type"] == "application/json"
    assert not {"origin", "cookie", "x-mt-client", "referer", "authorization"} & sent.keys()
    assert json.loads(body) == {"model": PULL_MODEL, "stream": True}

    layer_a = {"status": "pulling A", "digest": "sha256:a", "total": 100}
    layer_b = {"status": "pulling B", "digest": "sha256:b", "total": 50}
    pull_stream.send({**layer_a, "completed": 20})
    _wait_for_pull(
        client, state="pulling", status="pulling A", completed=20, total=100, progress=0.2
    )
    pull_stream.send({**layer_a, "completed": 60}, {**layer_b, "completed": 10})
    live = _wait_for_pull(
        client, state="pulling", status="pulling B", completed=70, total=150, progress=0.4667
    )
    duplicate = client.post("/llm/pull", headers=EXTENSION, json=params)
    assert duplicate.status_code == 200 and duplicate.json() == live
    busy = client.post("/llm/pull", headers=EXTENSION, json={**params, "model": MODEL})
    assert busy.status_code == 409
    assert busy.json() == {
        "detail": "Another model download is already in progress.",
        "code": "LOCAL_LLM_PULL_BUSY",
    }
    discovery = client.get("/llm/discover", headers=EXTENSION).json()
    assert discovery["pull_supported"] is True and discovery["pull"] == live
    assert discovery["providers"][0]["online"] is True

    pull_stream.send({**layer_a, "completed": 120}, {**layer_b, "completed": 30})
    _wait_for_pull(client, completed=130, total=150, progress=0.8667)
    pull_stream.send({**layer_b, "completed": 50}, {"status": "verifying"})
    _wait_for_pull(client, state="pulling", status="verifying", completed=150, progress=1.0)
    pull_stream.send({"status": "success"})
    done = _wait_for_pull(client, state="completed", status="success", progress=1.0, error=None)
    assert pull_stream.disconnected.wait(2)
    assert client.post("/llm/pull/cancel", headers=EXTENSION).json() == done
    discovery = client.get("/llm/discover", headers=EXTENSION).json()
    assert discovery["pull_supported"] is True and discovery["pull"] == done
    assert [row[1] for row in upstream.requests] == ["/api/pull", "/v1/models", "/v1/models"]


def test_pull_progress_ignores_invalid_counters_and_stale_layers():
    snapshot, layers = {}, {}
    bridge._update_pull_progress(snapshot, {"completed": 1, "total": 3}, layers)
    assert snapshot == {"completed": 1, "total": 3, "progress": 0.3333}
    for completed, total in ((-1, 5), (1, 0), (True, 2), (1, True), (None, 2), (1, "2"), (1.5, 3)):
        bridge._update_pull_progress(
            snapshot, {"completed": completed, "total": total, "digest": "A"}, layers
        )
    assert layers == {} and snapshot == {"completed": 1, "total": 3, "progress": 0.3333}
    for count in (8, 5):
        bridge._update_pull_progress(
            snapshot, {"completed": count, "total": 10, "digest": "A"}, layers
        )
    assert snapshot == {"completed": 8, "total": 10, "progress": 0.8}


@pytest.mark.parametrize(
    "data,error",
    [
        (b'{"error":"disk full"}\n{"status":"success"}\n', "disk full"),
        (json.dumps({"error": "x" * 400}).encode(), "x" * 300),
        (b'\n{"status":"pulling manifest"}\n', "Download stream ended unexpectedly."),
        (b"not json\n", "Invalid download stream."),
        (b"[]\n", "Invalid download stream."),
        (b"\xff\n", "Invalid download stream."),
    ],
)
def test_pull_stream_error_and_retry(client, upstream, data, error):
    upstream.raw = data
    params = {"model": PULL_MODEL, "base_url": upstream.url}
    assert client.post("/llm/pull", headers=EXTENSION, json=params).json()["state"] == "pulling"
    failed = _wait_for_pull(client, state="error", error=error)
    assert bridge.cancel_pull() == failed
    upstream.status = 503
    assert client.post("/llm/pull", headers=EXTENSION, json=params).status_code == 502
    assert bridge.get_pull_status() == failed
    upstream.status = 200
    upstream.raw = b'{"status":"success"}\n'
    assert bridge.start_pull(MODEL, upstream.url)["state"] == "pulling"
    _wait_for_pull(client, state="completed", model=MODEL, progress=1.0, error=None)


def test_pull_line_limit_before_newline(client, pull_stream):
    assert client.post("/llm/pull", headers=EXTENSION, json=pull_stream.params).status_code == 200
    # Keep the connection open and send a single oversized line across HTTP chunks.
    for _ in range(4):
        pull_stream.peer.sendall(b"4000\r\n" + b" " * 16384 + b"\r\n")
    pull_stream.peer.sendall(b"1\r\n{\r\n")
    _wait_for_pull(client, state="error", error="Invalid download stream.")
    assert pull_stream.disconnected.wait(2)


@pytest.mark.parametrize("chunked", [True, False])
def test_cancel_unblocks_read_and_allows_restart(client, upstream, pull_stream, chunked):
    pull_stream.chunked = chunked
    assert client.post("/llm/pull", headers=EXTENSION, json=pull_stream.params).status_code == 200
    pull_stream.send({"status": "a" * 200, "completed": 3, "total": 4})
    live = _wait_for_pull(client, status="a" * 120, completed=3, total=4, progress=0.75)
    job = bridge._pull_job
    result = client.post("/llm/pull/cancel", headers=EXTENSION)
    assert result.status_code == 200
    assert result.json() == {**live, "state": "cancelled", "error": None}
    assert pull_stream.disconnected.wait(2)
    pull_stream.consumer.join(timeout=2)
    assert pull_stream.consumer.daemon and not pull_stream.consumer.is_alive()
    assert job.connection is None and job.sock is None
    assert client.get("/llm/pull", headers=EXTENSION).json() == result.json()
    assert bridge.cancel_pull() == result.json()
    upstream.on_pull = None
    upstream.raw = b'{"status":"success"}\n'
    assert bridge.start_pull(MODEL, upstream.url)["state"] == "pulling"
    _wait_for_pull(client, state="completed", model=MODEL)


def test_reserve_and_cancel_while_waiting_for_headers(client, upstream, pull_stream):
    pull_stream.hold_headers = True
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(bridge.start_pull, **pull_stream.params)
        assert pull_stream.accepted.wait(2)
        reserved = bridge.get_pull_status()
        assert reserved["state"] == "pulling" and not first.done()
        assert bridge.start_pull(**pull_stream.params) == reserved
        with pytest.raises(bridge.PullBusy):
            bridge.start_pull(MODEL, upstream.url)
        with pytest.raises(bridge.InvalidLLMURL):
            bridge.start_pull(PULL_MODEL, upstream.url + "/proxy/v1")
        assert len(upstream.requests) == 1
        cancelled = client.post("/llm/pull/cancel", headers=EXTENSION).json()
        assert cancelled == {**reserved, "state": "cancelled"}
        upstream.on_pull = None
        upstream.raw = b'{"status":"success"}\n'
        assert bridge.start_pull(MODEL, upstream.url)["state"] == "pulling"
        assert first.result(timeout=2) == cancelled
        assert pull_stream.disconnected.wait(2)
        _wait_for_pull(client, state="completed", model=MODEL)


def test_lifespan_shutdown_cancels_pull(pull_stream):
    with TestClient(create_app(Settings(skip_model_init=True))) as http:
        assert http.post("/llm/pull", headers=EXTENSION, json=pull_stream.params).status_code == 200
        pull_stream.send({"status": "downloading"})
        _wait_for_pull(http, state="pulling", status="downloading")
    assert pull_stream.disconnected.wait(2)
    pull_stream.consumer.join(timeout=2)
    assert not pull_stream.consumer.is_alive()
    result = bridge.get_pull_status()
    assert result["state"] == "cancelled" and result["error"] is None


@pytest.mark.parametrize("headers_sent", [True, False])
def test_cancel_one_chat_interrupts_the_upstream_read(upstream, headers_sent):
    started, closed = threading.Event(), threading.Event()

    def hang(handler):
        if headers_sent:
            handler.send_response(200)
            handler.send_header("Content-Length", "100")
            handler.end_headers()
            handler.wfile.write(b"{")
        started.set()
        handler.connection.settimeout(4)
        try:
            if not handler.connection.recv(1):
                closed.set()
        except ConnectionResetError:
            closed.set()

    upstream.on_chat = hang
    stop = bridge.ChatCancellation()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(bridge.chat, upstream.url, None, PAYLOAD, stop)
        assert started.wait(2)
        upstream.on_chat = None
        try:
            assert bridge.chat(upstream.url, None, PAYLOAD)["status"] == 200
        finally:
            stop.cancel()
        assert closed.wait(2)
        with pytest.raises(bridge.LLMOffline):
            job.result(2)
        stop.cancel()
    assert len(upstream.requests) == 2


def test_cancelled_chat_submits_no_prompt_during_connect(upstream):
    stop = bridge.ChatCancellation()
    stop.cancel()
    with pytest.raises(bridge.LLMOffline):
        bridge.chat(upstream.url, None, PAYLOAD, stop)
    assert not upstream.requests


def test_offline_errors_and_timeouts_do_not_leak(client, monkeypatch, caplog):
    timeouts = []

    def offline(request, timeout, cancel=None):
        timeouts.append(timeout)
        raise TimeoutError(f"{KEY} {PROMPT}")

    monkeypatch.setattr(bridge, "_open_loopback", offline)
    params = {"base_url": OLLAMA, "api_key": KEY}
    for result in (
        client.post("/llm/models", json=params),
        client.post("/llm/chat", json={**params, "payload": PAYLOAD}),
    ):
        assert result.status_code == 502
        assert result.json()["code"] == "LOCAL_LLM_OFFLINE" and result.json()["detail"]
        assert KEY not in result.text and PROMPT not in result.text
    assert timeouts == [5, 90]
    assert KEY not in caplog.text and PROMPT not in caplog.text


def test_invalid_header_or_payload_never_reaches_upstream(client, upstream):
    params = {"base_url": upstream.url}
    for bad_key in ("token\r\nOrigin: bad", "token\n more", "token\x00", "🔑"):
        assert client.post("/llm/models", json={**params, "api_key": bad_key}).status_code == 422
    for invalid in (None, [], "prompt"):
        assert client.post("/llm/chat", json={**params, "payload": invalid}).status_code == 422
    assert not upstream.requests


@pytest.mark.parametrize("bad_json", [b'"\\ud800"', b"NaN", b'{"n":Infinity}', b"1e1000"])
def test_malformed_upstream_json_falls_back_safely(client, upstream, bad_json):
    upstream.raw = bad_json
    params = {"base_url": upstream.url}
    assert client.post("/llm/models", json=params).json() == {
        "status": 200,
        "models": [],
        "body": None,
    }
    assert client.post("/llm/chat", json={**params, "payload": {}}).json() == {
        "status": 200,
        "body": bad_json.decode(),
    }


def test_response_limit(client, upstream, monkeypatch):
    monkeypatch.setattr(bridge, "_MAX_RESPONSE", 8)
    upstream.raw = b"12345678"
    params = {"base_url": upstream.url, "payload": {}}
    assert client.post("/llm/chat", json=params).json()["body"] == 12345678
    upstream.raw += b"9"
    result = client.post("/llm/chat", json=params)
    assert result.status_code == 502 and result.json()["code"] == "LOCAL_LLM_OFFLINE"


def test_access_log_hides_rejected_query_credentials(tmp_path, monkeypatch):
    path = tmp_path / "server.log"
    monkeypatch.setattr(logging, "root", logging.RootLogger(logging.WARNING))
    configure_logging(path, console=False)
    logger = logging.getLogger("uvicorn.access")
    monkeypatch.setattr(logger, "parent", logging.root)
    try:
        for target in (f"/llm/discover?base_url=http://user:{KEY}@localhost", "/health?keep"):
            logger.info('%s - "%s %s HTTP/%s" %d', "client", "GET", target, "1.1", 400)
    finally:
        logging.root.handlers[0].close()
    text = path.read_text(encoding="utf-8")
    assert KEY not in text and "base_url" not in text
    assert "GET /llm/discover HTTP/1.1" in text and "GET /health?keep HTTP/1.1" in text
