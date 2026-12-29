"""Polite, cached HTTP access shared by all source clients."""

from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING, Literal, overload

import requests

from cuneiform.paths.data_root import REPO, data_dir

if TYPE_CHECKING:
    from pathlib import Path

ROOT = REPO
CACHE = data_dir() / "cache"          # under the data root (IDEAS I-326)
USER_AGENT = "cuneiform-research-pipeline/0.1 (non-commercial academic research)"

_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT
_last: dict[str, float] = {}
MIN_INTERVAL = 0.35  # seconds between requests to the same host


def _throttle(url: str) -> None:
    host = url.split("/")[2]
    wait = MIN_INTERVAL - (time.time() - _last.get(host, 0))
    if wait > 0:
        time.sleep(wait)
    _last[host] = time.time()


def cache_path(url: str, headers: dict[str, str] | None = None, suffix: str = "") -> Path:
    key = url + repr(sorted((headers or {}).items()))
    h = hashlib.sha1(key.encode()).hexdigest()
    return CACHE / h[:2] / (h + suffix)


@overload
def get(url: str, *, headers: dict[str, str] | None = None, binary: Literal[False] = False, refresh: bool = False,
        retries: int = 4, timeout: int = 60, cache: bool = True) -> str | None: ...


@overload
def get(url: str, *, headers: dict[str, str] | None = None, binary: Literal[True], refresh: bool = False,
        retries: int = 4, timeout: int = 60, cache: bool = True) -> bytes | None: ...


def get(url: str, *, headers: dict[str, str] | None = None, binary: bool = False,
        refresh: bool = False, retries: int = 4, timeout: int = 60,
        cache: bool = True) -> str | bytes | None:
    """GET with on-disk cache. Returns text/bytes, or None on 404."""
    p = cache_path(url, headers, ".bin" if binary else ".txt")
    miss = p.with_suffix(".404")
    if cache and not refresh:
        if p.exists():
            return p.read_bytes() if binary else p.read_text(encoding="utf-8")
        if miss.exists():
            return None
    for attempt in range(retries):
        _throttle(url)
        try:
            r = _session.get(url, headers=headers, timeout=timeout)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 404:
            if cache:
                miss.parent.mkdir(parents=True, exist_ok=True)
                miss.touch()
            return None
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(3 * 2 ** attempt)
            continue
        r.raise_for_status()
        if cache:
            p.parent.mkdir(parents=True, exist_ok=True)
            if binary:
                p.write_bytes(r.content)
            else:
                p.write_text(r.text, encoding="utf-8")
        return r.content if binary else r.text
    raise RuntimeError(f"failed after {retries} attempts: {url}")


def head(url: str, *, retries: int = 4, timeout: int = 60) -> dict[str, str] | None:
    """HEAD, never cached: the response headers (lower-case names), or None on 404. Retries and the per-host interval
    as get(); an unreachable server or any other error status raises, as get() does."""
    for attempt in range(retries):
        _throttle(url)
        try:
            r = _session.head(url, timeout=timeout, allow_redirects=True)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 404:
            return None
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(3 * 2 ** attempt)
            continue
        r.raise_for_status()
        return {k.lower(): v for k, v in r.headers.items()}
    raise RuntimeError(f"failed after {retries} attempts: HEAD {url}")
