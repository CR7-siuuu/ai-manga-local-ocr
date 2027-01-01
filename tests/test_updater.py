import io
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from urllib.error import HTTPError, URLError
from urllib.request import HTTPSHandler, ProxyHandler, build_opener
from urllib.response import addinfourl

import pytest

from app import __version__, updater
from app.updater import (
    UpdateChecker,
    UpdateInfo,
    fetch_latest_version,
    is_newer_version,
    parse_version,
)


@pytest.mark.parametrize(
    "raw,expected,newer",
    [
        ("v0.2.7", (0, 2, 7), True),
        ("0.2.6", (0, 2, 6), False),
        ("0.2.5", (0, 2, 5), False),
        ("0.3.0", (0, 3, 0), True),
        ("1.0.0", (1, 0, 0), True),
        (" \tv0.2.10\n", (0, 2, 10), True),
        ("0.0.0", (0, 0, 0), False),
    ],
)
def test_versions(raw, expected, newer):
    assert parse_version(raw) == expected
    assert is_newer_version(raw, "v0.2.6") is newer
    assert not is_newer_version(raw, raw)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        123,
        "",
        " ",
        "v",
        "V1.0.0",
        "0.3",
        "1.2.3.4",
        "v-1.0.0",
        "1. 2.3",
        "0.2.7-beta1",
        "v1.2.3+build",
        "release/v0.2.7",
        "1.2.3\nx",
        "latest",
    ],
)
def test_invalid_versions(invalid):
    assert parse_version(invalid) is None
    assert not is_newer_version(invalid)
    assert not is_newer_version("2.0.0", invalid)


@pytest.fixture
def opener(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(updater, "build_opener", factory)
    return factory.return_value.open


def test_fetch_only_official_metadata(opener):
    payload = {
        "tag_name": " v0.2.7 ",
        "draft": False,
        "prerelease": False,
        "html_url": "https://example.org/untrusted",
        "assets": [{"browser_download_url": "https://example.org/other.exe"}],
    }
    opener.return_value = io.BytesIO(json.dumps(payload).encode())
    assert fetch_latest_version() == "0.2.7"
    opener.assert_called_once()
    request = opener.call_args.args[0]
    assert (
        request.full_url
        == "https://api.github.com/repos/CR7-siuuu/ai-manga-local-ocr/releases/latest"
    )
    assert request.get_method() == "GET"
    assert request.get_header("Accept") == "application/vnd.github+json"
    assert request.get_header("User-agent") == f"ai-manga-local-ocr/{__version__}"
    assert opener.call_args.kwargs == {"timeout": 5.0}
    assert opener.return_value.closed


@pytest.mark.parametrize(
    "release",
    [
        {"tag_name": "v1.0.0", "draft": True},
        {"tag_name": "v1.0.0", "prerelease": True},
        {"tag_name": "0.2.7-beta1"},
        {"tag_name": "https://example.org/x.zip"},
        {"tag_name": 7},
        {"tag_name": None},
        {},
        [{"tag_name": "v1.0.0"}],
        None,
    ],
)
def test_ignore_invalid_releases(opener, release):
    opener.return_value = io.BytesIO(json.dumps(release).encode())
    assert fetch_latest_version(timeout=1.25) is None
    assert opener.call_args.kwargs == {"timeout": 1.25}


def test_large_response_is_bounded(opener):
    body = io.BytesIO(b'{"tag_name":"1.0.0"}' + b" " * updater._MAX_RESPONSE_BYTES)
    opener.return_value = body
    assert fetch_latest_version() is None


def test_metadata_request_does_not_follow_redirects(monkeypatch):
    # Exercise urllib's real redirect handling with an in-memory HTTPS transport.
    requests = []

    class Redirect(HTTPSHandler):
        def https_open(self, request):
            requests.append(request.full_url)
            headers = {"location": "https://example.org/installer.zip"}
            response = addinfourl(io.BytesIO(), headers, request.full_url, 302)
            response.msg = "Found"
            return response

    def offline_opener(*handlers):
        return build_opener(ProxyHandler({}), Redirect(), *handlers)

    monkeypatch.setattr(updater, "build_opener", offline_opener)
    assert UpdateChecker().check() == UpdateInfo(checked=True, error=True)
    assert requests == [updater.GITHUB_LATEST_API_URL]


@pytest.mark.parametrize(
    "failure", [URLError("offline"), TimeoutError(), HTTPError("url", 403, "denied", {}, None)]
)
def test_network_failure_is_quiet_and_cached(opener, caplog, failure):
    opener.side_effect = failure
    checker = UpdateChecker()
    with caplog.at_level(logging.DEBUG, logger=updater.__name__):
        assert checker.check() == UpdateInfo(checked=True, error=True)
        assert checker.check() == checker.snapshot()
    opener.assert_called_once()
    assert caplog.records
    assert all(r.levelno <= logging.INFO and r.exc_info is None for r in caplog.records)


def test_failed_refresh_preserves_last_valid_release_then_recovers(opener):
    opener.side_effect = [
        io.BytesIO(b'{"tag_name":"v0.2.7"}'),
        io.BytesIO(b"broken json"),
        io.BytesIO(b'{"draft":true}'),
        io.BytesIO(b'{"tag_name":"0.2.6"}'),
    ]
    checker = UpdateChecker()
    first = checker.check()
    assert first == UpdateInfo(latest_version="0.2.7", checked=True, update_available=True)
    for _ in range(2):
        result = checker.check(force=True)
        assert result.checked and result.error
        assert result.latest_version == first.latest_version and result.update_available
        assert checker.snapshot() == result
    assert checker.check(force=True) == UpdateInfo(latest_version="0.2.6", checked=True)


def test_cache_expiry_and_force(monkeypatch):
    clock = Mock()
    clock.monotonic.return_value = 0.0
    monkeypatch.setattr(updater, "time", clock)
    fetch = Mock(side_effect=["0.2.5", "v0.2.7", "1.0.0"])
    checker = UpdateChecker(fetcher=fetch)
    assert checker.snapshot() == UpdateInfo()
    first = checker.check()
    assert first.checked and not first.update_available and not first.error
    clock.monotonic.return_value = 6 * 3600 - 0.01
    assert checker.check() == first
    checker.check_async()
    fetch.assert_called_once()
    clock.monotonic.return_value = 6 * 3600
    assert checker.check().latest_version == "0.2.7"
    assert checker.check(force=True).latest_version == "1.0.0"
    assert fetch.call_count == 3


def test_async_coalesces_checks_without_blocking_snapshots():
    entered, release = threading.Event(), threading.Event()
    workers = []

    def fetch():
        workers.append(threading.current_thread())
        entered.set()
        if not release.wait(5):
            raise TimeoutError
        return "0.2.7"

    checker = UpdateChecker(fetcher=fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            pool.submit(checker.check_async).result(timeout=2)
            assert entered.wait(2)
            assert workers[0].daemon
            for _ in range(5):
                checker.check_async()
            assert pool.submit(checker.snapshot).result(timeout=2) == UpdateInfo()
        finally:
            release.set()
        assert checker.check() == UpdateInfo(
            latest_version="0.2.7", update_available=True, checked=True
        )
    assert len(workers) == 1
