"""Where the viewer gets a tablet's photo (IDEAS I-351, I-495): one rule for the full viewer, the lite / portable viewer
and a page whose visitor's browser loads the photo, in one of two explicit modes (choose; there is no fallback from one mode to the other).

mode "local" (a viewer run on this machine: server.py, `cuneiform viewer`):
  1. the local photo, <data root>/img/<pid>.jpg, when it exists: the photo the readers read;
  2. else the source's photo, fetched once by the server into the photo cache and served from there, so the full
     photo, the face crops and the overlays all come from one file. Its URL: the image_url of a provenance sidecar
     left beside the missing photo, else CDLI's /dl/photo/<P>.jpg for a P-number, else eBL's fragment photo
     ({EBL}/fragments/<id>/photo) for an eBL fragment number (EBL_ID) (cuneiform.portable.photos' hosts: $CUNEIFORM_CDLI_URL and
     $CUNEIFORM_EBL_API point them at a mirror or a local test server). eBL photos are kept at most EBL_MAX_SIDE px on
     the long side, as the pipeline keeps them (scripts/data/ebl_photos.py), so a run's positions fit them;
  3. else none: the page says there is no photo.

mode "browser" (a published page, e.g. the site built from I-529's release files; viewer_images.browser_photo and
viewer_images.browser_tablet give its record): the source's URL by the same URL rule, which the visitor's browser
loads itself; nothing is fetched, cached or served by us, and the local photo is never used (it is not published). A
photo with no public source (a portable read of a local file) is none. The page checks the photo it received against
the one read (static/shared.js photoCheck, the reference behaviour: its SHA-256 where the source lets the browser read the bytes,
SOURCE_CORS, and its size against the size read, after eBL's EBL_MAX_SIDE) and draws no overlay on a photo that
changed at the source.

The cache is <VIEWER_CACHE or tools/viewer/.cache>/photos (outside git): <id>.jpg, and <id>.json saying where it came
from (URL, the final URL after redirects, status, SHA-256 of the bytes served, size, when). A failed fetch is kept as
<id>.miss.json for MISS_TTL_S, so a page does not ask the source again on every view. Requests are polite: one at a
time per host (a lock), at least MIN_INTERVAL_S apart, with a connect and a read timeout and a cap on the whole
download (TOTAL_S, MAX_BYTES). Every failure is a PhotoUnavailable whose message says what happened in plain words
(no photo at the source, refused, too slow, not an image), which the page shows instead of a bare "server error"."""
from __future__ import annotations

from typing import Any
import hashlib
import json
import os
import re
import threading
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE: Path = Path(os.environ.get("VIEWER_CACHE") or HERE / ".cache") / "photos"
USER_AGENT = "cuneiform-viewer/0.1 (research; one request at a time)"
MIN_INTERVAL_S = 0.5          # between two requests to one host
CONNECT_S, READ_S = 10.0, 30.0
TOTAL_S = 120.0               # the whole download
MAX_BYTES = 80_000_000
MISS_TTL_S = 24 * 3600        # a failed fetch is not retried for a day (delete <id>.miss.json to retry now)
EBL_MAX_SIDE = 2400           # scripts/data/ebl_photos.py MAX_SIDE, cuneiform.portable.photos.EBL_MAX_SIDE
PNUM = re.compile(r"^P\d{6}$")
# an eBL fragment number as the runs and eBL's URLs write it: a collection siglum and a number (BM.12345, K.7618,
# UM.29-13-123, Sp-III.45, CBS.1234.A) or a registration number (1876,1117.2653); not the view variants (<id>__v0) or
# renderings (HS_1008b_back) that some runs read, which eBL does not know (asking it for them is a wasted request)
EBL_ID = re.compile(r"^(?:[A-Za-z][A-Za-z-]*|\d+(?:,\d+)?)\.\d[0-9A-Za-z.-]*$")
MODES = ("local", "browser")
# Whether a site lets a page on another origin read its photo's bytes (an Access-Control-Allow-Origin header on the
# photo), so the visitor's browser can check the photo's SHA-256. Measured 2026-12-06 with GET requests carrying an
# Origin header (IDEAS I-495): CDLI's /dl/photo/<P>.jpg answers with no CORS header; eBL's /fragments/<id>/photo
# answers "Access-Control-Allow-Origin: *". A site not measured counts as not allowing it.
SOURCE_CORS = {"CDLI": False, "eBL": True}


class PhotoUnavailable(RuntimeError):
    """The photo could not be had from its source; the message is for the page. lasting: the source's answer (no
    photo, refused, not an image), remembered for MISS_TTL_S; else a passing failure (offline, too slow), retried on
    the next view."""

    def __init__(self, message: str, lasting: bool = False):
        super().__init__(message)
        self.lasting = lasting


_HOST_LOCKS: dict[str, threading.Lock] = {}
_ID_LOCKS: dict[str, threading.Lock] = {}
_LAST: dict[str, float] = {}
_GUARD = threading.Lock()


def _lock(table: dict[str, threading.Lock], key: str) -> threading.Lock:
    with _GUARD:
        return table.setdefault(key, threading.Lock())


def site(name: str | None, url: str) -> str | None:
    """"CDLI" or "eBL", the site a photo comes from, by a source name (a rule's "eBL", a sidecar's "eBL (Electronic
    Babylonian Library)") or by its URL's host (the sites' own, or $CUNEIFORM_CDLI_URL / $CUNEIFORM_EBL_API's); None
    for another site."""
    from cuneiform.portable import photos as PP
    host = urllib.parse.urlsplit(url).netloc
    for s, bases in (("eBL", (PP.EBL_DEFAULT, PP.ebl_base())), ("CDLI", (PP.CDLI_DEFAULT, PP.cdli_base()))):
        if (name or "").strip().startswith(s) or host in {urllib.parse.urlsplit(b).netloc for b in bases}:
            return s
    return None


def max_side(source: str | None) -> int:
    """The long side the pipeline keeps a photo from SOURCE (a site) at: EBL_MAX_SIDE for eBL, else 0 (as served)."""
    return EBL_MAX_SIDE if source == "eBL" else 0


def remote_source(pid: str, local: Path) -> dict[str, Any] | None:
    """{"url", "source" (CDLI | eBL, else a sidecar's own source or its URL's host), "image_kind" (photo, or a sidecar's
    kind)} of PID's photo at its source, or None when no rule knows it. LOCAL is the local photo's path: a provenance
    sidecar beside it names the URL first."""
    from cuneiform import provenance as PROV
    from cuneiform.portable import photos as PP
    side = PROV.read(local)
    if side is not None and isinstance(side.get("image_url"), str) and re.match(r"^https?://", side["image_url"]):
        url = side["image_url"]
        return {"url": url, "source": site(side.get("source"), url) or side.get("source") or urllib.parse.urlsplit(url).netloc,
                "image_kind": side.get("kind") or "photo"}
    if PNUM.match(pid):
        return {"url": f"{PP.cdli_base()}/dl/photo/{pid}.jpg", "source": "CDLI", "image_kind": "photo"}
    if EBL_ID.match(pid):
        return {"url": f"{PP.ebl_base()}/fragments/{urllib.parse.quote(pid, safe='')}/photo", "source": "eBL",
                "image_kind": "photo"}
    return None


def choose(pid: str, local: Path, mode: str) -> dict[str, Any] | None:
    """PID's photo by the rule of MODE (module docstring), or None when there is none:
    local:   {"kind": "local", "path"} when LOCAL exists, else {"kind": "remote", "url", "source", "image_kind",
             "cached"}, which fetch brings into the cache;
    browser: {"kind": "browser", "url", "source", "image_kind", "cors"}: the URL the visitor's browser loads, and
             whether the site lets it read the bytes (SOURCE_CORS)."""
    if mode not in MODES:
        raise ValueError(f"photo mode {mode!r}: one of {', '.join(MODES)}")
    if mode == "local" and local.exists():
        return {"kind": "local", "path": local}
    src = remote_source(pid, local)
    if src is None:
        return None
    if mode == "local":
        return {"kind": "remote", **src, "cached": cached(pid) is not None}
    return {"kind": "browser", **src, "cors": SOURCE_CORS.get(src["source"], False)}


def served_sha256(rec: dict[str, Any] | None, source: str) -> str | None:
    """The SHA-256 of a photo's bytes as its source served them, from its provenance record REC, for the browser's
    check: eBL's source_sha256 (the kept file is downscaled and re-encoded, so its own hash is not the source's); a
    CDLI photo is kept as served (cuneiform.portable.photos.fetch_cdli), so its sha256 is. None when not recorded."""
    rec = rec or {}
    h = rec.get("source_sha256") if source == "eBL" else rec.get("sha256") if source == "CDLI" else None
    return str(h).lower() if isinstance(h, str) and len(h) == 64 else None


def cached(pid: str) -> Path | None:
    p = CACHE / f"{pid}.jpg"
    return p if p.is_file() else None


def record(pid: str) -> dict[str, Any] | None:
    """The cache's record of PID's fetched photo ({url, final_url, ...}), or None."""
    p = CACHE / f"{pid}.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except (OSError, ValueError):
        return None


def _miss(pid: str, url: str) -> str:
    """Why the last fetch of URL failed, when it failed less than MISS_TTL_S ago; else ""."""
    p = CACHE / f"{pid}.miss.json"
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if m.get("url") != url or time.time() - float(m.get("t", 0)) > MISS_TTL_S:
        return ""
    return str(m.get("message") or "")


def _write(p: Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(p)


def fetch(pid: str, src: dict[str, Any]) -> Path:
    """PID's photo from SRC (remote_source) into the cache, or the cached copy; PhotoUnavailable says why not."""
    hit = cached(pid)
    if hit is not None:
        return hit
    with _lock(_ID_LOCKS, pid):                   # two pages asking at once: one fetch
        hit = cached(pid)
        if hit is not None:
            return hit
        url = src["url"]
        why = _miss(pid, url)
        if why:
            raise PhotoUnavailable(f"{why} (remembered for a day: delete {CACHE / (pid + '.miss.json')} to retry now)")
        try:
            body, meta = _download(url, src["source"])
            img, served = _decode(body, url, src["source"], max_side(src["source"]))
        except PhotoUnavailable as e:
            if not e.lasting:
                raise
            _write(CACHE / f"{pid}.miss.json", json.dumps({"url": url, "message": str(e), "t": time.time()}).encode())
            raise
        h, w = img.shape[:2]
        if max_side(src["source"]) and max(h, w) > EBL_MAX_SIDE:  # as the pipeline keeps eBL photos
            import cv2
            sc = EBL_MAX_SIDE / max(h, w)
            img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        if [int(img.shape[1]), int(img.shape[0])] != served:            # decoded smaller, or resized: kept as shown
            import cv2
            _ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            keep, meta["resized_from"] = buf.tobytes(), served
        else:
            keep = body
        meta.update(width=int(img.shape[1]), height=int(img.shape[0]), source=src["source"],
                    sha1=hashlib.sha1(keep).hexdigest())
        _write(CACHE / f"{pid}.json", json.dumps(meta, indent=1).encode())    # the record first: the photo marks it done
        _write(CACHE / f"{pid}.jpg", keep)
        return CACHE / f"{pid}.jpg"


def _check_status(r: Any, url: str, source: str) -> None:
    """_download's answer R refused unless 200: 404, 401/403 and other 4xx are lasting, the rest transient."""
    if r.status_code == 404:
        raise PhotoUnavailable(f"{source} has no photo of this tablet ({url} answered 404 Not Found)", lasting=True)
    if r.status_code in (401, 403):
        raise PhotoUnavailable(f"{source} refused the photo ({url} answered {r.status_code}: it needs a "
                               "login, or the image is restricted)", lasting=True)
    if r.status_code != 200:
        raise PhotoUnavailable(f"{source} did not serve the photo ({url} answered {r.status_code} "
                               f"{r.reason or ''}".rstrip() + ")", lasting=400 <= r.status_code < 500)


def _read_body(r: Any, url: str, source: str, t0: float) -> bytes:
    """The streamed body of _download's answer R; over MAX_BYTES or past TOTAL_S since T0 stops."""
    chunks, n = [], 0
    for c in r.iter_content(1 << 16):
        chunks.append(c)
        n += len(c)
        if n > MAX_BYTES:
            raise PhotoUnavailable(f"the photo at {url} is larger than {MAX_BYTES // 1_000_000} MB")
        if time.time() - t0 > TOTAL_S:
            raise PhotoUnavailable(f"{source} was too slow: the photo at {url} was not complete after "
                                   f"{TOTAL_S:.0f} s")
    return b"".join(chunks)


def _download(url: str, source: str) -> tuple[bytes, dict[str, Any]]:
    import requests
    host = urllib.parse.urlsplit(url).netloc
    with _lock(_HOST_LOCKS, host):               # one request at a time per host
        wait = MIN_INTERVAL_S - (time.time() - _LAST.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        t0 = time.time()
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=(CONNECT_S, READ_S), stream=True,
                             allow_redirects=True)
            try:
                _check_status(r, url, source)
                body = _read_body(r, url, source, t0)
                meta = {"url": url, "final_url": r.url, "redirects": [h.url for h in r.history], "status": r.status_code,
                        "content_type": r.headers.get("Content-Type"), "bytes": len(body),
                        "sha256": hashlib.sha256(body).hexdigest(), "seconds": round(time.time() - t0, 2),
                        "fetched": time.strftime("%Y-%m-%dT%H:%M:%S")}
            finally:
                r.close()
        except requests.TooManyRedirects:
            raise PhotoUnavailable(f"{source} sent the request for {url} round too many redirects") from None
        except (requests.ConnectTimeout, requests.ReadTimeout):
            raise PhotoUnavailable(f"{source} did not answer in time ({url}: no answer within "
                                   f"{CONNECT_S:.0f} s to connect or {READ_S:.0f} s between data)") from None
        except requests.ConnectionError as e:
            raise PhotoUnavailable(f"{source} could not be reached ({url}: {type(e).__name__}; offline?)") from None
        except requests.RequestException as e:
            raise PhotoUnavailable(f"the photo at {url} could not be fetched ({type(e).__name__}: {e})") from None
        finally:
            _LAST[host] = time.time()
    return body, meta


def _decode(body: bytes, url: str, source: str, keep_side: int = 0):
    """(the image in BODY (BGR), its size as served [W, H]). With KEEP_SIDE, decoded at 1/2, 1/4 or 1/8 scale when the long side still stays at
    least KEEP_SIDE (cuneiform.imaging.reencode: a ~16k px British Museum photo costs over half a GB in
    full)."""
    import io

    import cv2
    import numpy as np
    buf = np.frombuffer(body, np.uint8)
    flag, size = cv2.IMREAD_COLOR, (0, 0)            # size: as served, read from the header (when KEEP_SIDE)
    if keep_side and body:
        try:
            from PIL import Image
            with Image.open(io.BytesIO(body)) as pim:
                size = pim.size
        except Exception:  # noqa: BLE001  (not a header PIL reads: decoded in full, or refused below)
            size = (0, 0)
        long_side = max(size)
        for f, fl in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2)):
            if long_side // f >= keep_side:
                flag = fl
                break
    img = cv2.imdecode(buf, flag) if body else None
    if img is None:
        raise PhotoUnavailable(f"{source} answered {url} with something that is not an image ({len(body)} bytes)",
                               lasting=True)
    if flag == cv2.IMREAD_COLOR:
        return img, [int(img.shape[1]), int(img.shape[0])]
    return img, [int(v) for v in size]                # reduced only when the header gave the size
