"""Check GitHub release metadata without downloading or installing updates."""

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from http.client import HTTPException
from urllib.request import HTTPRedirectHandler, Request, build_opener

from app import __version__

GITHUB_LATEST_API_URL = "https://api.github.com/repos/CR7-siuuu/ai-manga-local-ocr/releases/latest"
RELEASES_LATEST_URL = "https://github.com/CR7-siuuu/ai-manga-local-ocr/releases/latest"
CACHE_TTL_SECONDS = 6 * 3600
REQUEST_TIMEOUT_SECONDS = 5.0
_MAX_RESPONSE_BYTES = 1024 * 1024
log = logging.getLogger(__name__)


def parse_version(raw: str) -> tuple[int, int, int] | None:
    if not isinstance(raw, str):
        return None
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", raw.strip(), re.ASCII)
    if not match:
        return None
    try:
        return int(match[1]), int(match[2]), int(match[3])
    except ValueError:  # Exceeds Python's integer string conversion limit.
        return None


def is_newer_version(latest: str, current: str = __version__) -> bool:
    candidate, installed = parse_version(latest), parse_version(current)
    return candidate is not None and installed is not None and candidate > installed


def _normalized_version(raw: str | None) -> str | None:
    version = parse_version(raw) if raw else None
    return ".".join(map(str, version)) if version else None


@dataclass(frozen=True)
class UpdateInfo:
    current_version: str = __version__
    latest_version: str | None = None
    update_available: bool = False
    checked: bool = False
    error: bool = False


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_latest_version(timeout: float = REQUEST_TIMEOUT_SECONDS) -> str | None:
    request = Request(
        GITHUB_LATEST_API_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"ai-manga-local-ocr/{__version__}",
        },
    )
    with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
        body = response.read(_MAX_RESPONSE_BYTES + 1)
    if len(body) > _MAX_RESPONSE_BYTES:
        return None
    release = json.loads(body)
    if not isinstance(release, dict) or release.get("draft") or release.get("prerelease"):
        return None
    return _normalized_version(release.get("tag_name"))


class UpdateChecker:
    """Share one in-flight request. Snapshot readers never wait for the network."""

    def __init__(self, fetcher: Callable[[], str | None] | None = None):
        self._fetcher = fetcher or fetch_latest_version
        self._condition = threading.Condition(threading.Lock())
        self._checking = False
        self._info = UpdateInfo()
        self._last_check = 0.0

    def snapshot(self) -> UpdateInfo:
        with self._condition:
            return self._info

    def _fresh(self) -> bool:
        return self._info.checked and time.monotonic() - self._last_check < CACHE_TTL_SECONDS

    def check(self, force: bool = False) -> UpdateInfo:
        with self._condition:
            if not force and self._fresh():
                return self._info
            if self._checking:
                self._condition.wait_for(lambda: not self._checking)
                return self._info
            self._checking = True
        return self._refresh()

    def check_async(self) -> None:
        with self._condition:
            if self._checking or self._fresh():
                return
            self._checking = True
            try:
                threading.Thread(target=self._refresh, name="update-check", daemon=True).start()
            except RuntimeError:
                self._checking = False
                log.debug("Could not start update check")

    def _refresh(self) -> UpdateInfo:
        info = None
        try:
            latest = _normalized_version(self._fetcher())
            if latest is None:
                raise ValueError("Invalid release")
            info = UpdateInfo(
                latest_version=latest,
                update_available=is_newer_version(latest),
                checked=True,
            )
        except (OSError, HTTPException, ValueError, RuntimeError) as exc:
            log.debug("Update check failed (%s)", type(exc).__name__)
        finally:
            with self._condition:
                if info is None:
                    info = replace(self._info, checked=True, error=True)
                self._info = info
                self._last_check = time.monotonic()
                self._checking = False
                self._condition.notify_all()
        return info
