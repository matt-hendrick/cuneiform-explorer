"""Serial anonymous requests for benchmark inputs from CDLI and eBL."""
from email.utils import parsedate_to_datetime
from http.client import HTTPException
import math
import time
from urllib.error import HTTPError
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

AGENT = "CuneiformBenchmark/1.0 (+https://cuneiformexplorer.org/benchmark/)"
DELAY = {"cdli.earth": 60, "www.ebl.lmu.de": 10}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args):
        return None


def retry_after(value):
    if not value:
        return 0
    value = value.strip()
    if value.isascii() and value.isdigit():
        return int(value)
    try:
        return max(0, math.ceil(parsedate_to_datetime(value).timestamp() - time.time()))
    except (OverflowError, TypeError, ValueError, OSError):
        return math.inf


class Client:
    def __init__(self):
        self.opener = build_opener(NoRedirect())
        self.next_request = {}
        self.stopped = {}

    def request(self, url, host, limit):
        wait = self.next_request.get(host, 0) - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            req = Request(url, headers={"User-Agent": AGENT})
            with self.opener.open(req, timeout=60) as res:
                if res.status != 200:
                    raise ValueError(f"unexpected HTTP {res.status}")
                expected = res.length
                if expected is not None and expected > limit:
                    raise ValueError("response too large")
                data = res.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("response too large")
                # A size-limited HTTPResponse.read can return a prefix on early EOF.
                if expected is not None and len(data) != expected:
                    raise HTTPException("incomplete response")
                return data
        finally:
            self.next_request[host] = time.monotonic() + DELAY[host]

    def get(self, url, limit):
        retries = 0
        for _ in range(6):
            parts = urlsplit(url)
            host = parts.netloc
            if parts.scheme != "https" or host not in DELAY or ".." in unquote(parts.path).split("/"):
                raise ValueError("unapproved source or redirect")
            if host in self.stopped:
                raise ValueError(self.stopped[host])
            after = 0
            try:
                return self.request(url, host, limit)
            except HTTPError as exc:
                exc.close()
                after = retry_after(exc.headers.get("Retry-After"))
                message = f"HTTP {exc.code} from {host}"
                if after > 300:
                    self.stopped[host] = f"{host} requested a delay. Retry later."
                    raise ValueError(self.stopped[host]) from exc
                if after:
                    self.next_request[host] = time.monotonic() + max(DELAY[host], after)
                if exc.code in (301, 302, 303, 307, 308) and exc.headers.get("Location"):
                    url = urljoin(url, exc.headers["Location"])
                    continue
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise ValueError(message) from exc
            except (OSError, HTTPException):
                message = f"connection failed for {host}"
            if retries >= 2:
                self.stopped[host] = message + " (requests paused)"
                raise ValueError(self.stopped[host])
            retries += 1
            self.next_request[host] = time.monotonic() + max(DELAY[host] * 2**retries, after)
        raise ValueError("too many redirects")
