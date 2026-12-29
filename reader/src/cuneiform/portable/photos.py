"""Photos on demand for the portable reader (IDEAS I-335): a local file, a CDLI P-number or an eBL museum number becomes
<home>/data/img/<id>.jpg, the photo cache the reader and the viewer read, with its provenance sidecar
(cuneiform.provenance: source, image URL, page URL, SHA-1, size, retrieved) and one line in data/fetch/fetched.jsonl
per download (id, URL, SHA-256 of the bytes served and of the file kept, size, time).

  P-number (P123456, p123456)  CDLI: GET {CDLI}/dl/photo/<P>.jpg, the photo as served (JPEG checked), and the object type
                               from {CDLI}/artifacts/<n>.json (artifact_type), which the view selection needs (an
                               envelope in it picks the tablet of a tablet-and-envelope photo; viewfilter.py)
  an image file                copied as it is, id <stem>_<first 8 hex of its SHA-256> (two files with one name stay apart)
  anything else                an eBL museum number (K.7618, BM.12345): GET {EBL}/fragments/<id>/photo. eBL serves the
                               photos of its public fragments without a login (checked 2026-11-30 on K.7618: 200,
                               image/jpeg); a fragment without a photo answers 404, and a restricted one 401/403, which
                               needs an eBL account's bearer token: not supported, the read stops and says so. British
                               Museum photos run to ~16k px: kept at most 2,400 px on the long side and re-encoded at
                               JPEG q92, as the training photos (scripts/data/ebl_photos.py; §53: no change to
                               reading); the SHA-256 of the bytes eBL served is recorded beside the kept file's, and
                               the sidecar's "transform" record (imaging.reencode, I-705) how the one became the other.

A photo already in the cache with a provenance record of the same image URL is not fetched again (its SHA-1 is checked
against the record: a changed file stops). A different recorded source also stops the fetch before replacing anything.
At most one request per MIN_INTERVAL seconds per host. The hosts can be
pointed elsewhere (a mirror, or a local test server): $CUNEIFORM_CDLI_URL, $CUNEIFORM_EBL_API."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import requests

    from .home import Home

CDLI_ENV = "CUNEIFORM_CDLI_URL"
EBL_ENV = "CUNEIFORM_EBL_API"
CDLI_DEFAULT, EBL_DEFAULT = "https://cdli.earth", "https://www.ebl.lmu.de/api"
USER_AGENT = "cuneiform-portable/0.1 (research)"
MIN_INTERVAL = 0.5            # seconds between two requests to one host (<= 2 per second)
EBL_MAX_SIDE = 2400           # as scripts/data/ebl_photos.py MAX_SIDE
EBL_QUALITY = 92              # ... and its JPEG quality
SAFE = re.compile(r"^[A-Za-z0-9_.,-]+$")     # the ids the viewer serves (tools/viewer/viewer_core.SAFE)
PNUM = re.compile(r"^[Pp](\d{1,6})$")
# Missing filenames must not become eBL requests. Include camera formats even when OpenCV cannot decode them.
IMAGE_EXT = (
    ".jpg", ".jpeg", ".jpe", ".jfif", ".jp2", ".jxl", ".png", ".tif", ".tiff", ".bmp", ".webp", ".gif",
    ".heic", ".heif", ".hif", ".avif", ".dng", ".raw", ".arw", ".cr2", ".cr3", ".nef", ".nrw", ".orf",
    ".raf", ".rw2", ".pef", ".srw", ".rwl", ".3fr", ".iiq", ".mos", ".erf", ".x3f", ".dcr", ".crw",
)

_last: dict[str, float] = {}


class FetchError(Exception):
    pass


@dataclass
class Photo:
    id: str
    kind: str                 # cdli | ebl | file
    path: Path
    url: str | None
    sha256: str               # of the file kept in the cache
    object_type: str | None   # CDLI artifact_type, lower case; None for eBL and local files
    cache: str                # hit | fetched | copied
    record: dict = field(default_factory=dict)
    original: str | None = None   # local path requested now; the cache record keeps its first source


def cdli_base() -> str:
    return os.environ.get(CDLI_ENV, CDLI_DEFAULT).rstrip("/")


def ebl_base() -> str:
    return os.environ.get(EBL_ENV, EBL_DEFAULT).rstrip("/")


def classify(arg: str) -> tuple[str, str]:
    """(kind, key): ("file", path), ("cdli", "P123456") or ("ebl", museum number)."""
    p = Path(arg)
    if p.is_file():
        return "file", str(p)
    key = arg.strip()
    if p.is_dir() or (arg != key and Path(key).is_dir()):
        raise FetchError(f"{arg}: this is a directory. Specify the image files inside it.")
    if key.rstrip(". ").lower().endswith(IMAGE_EXT) or "/" in key or "\\" in key or key[1:2] == ":":
        raise FetchError(f"{arg}: no such file")
    m = PNUM.match(key)
    if m:
        return "cdli", f"P{int(m.group(1)):06d}"
    if not SAFE.match(key):
        raise FetchError(f"{arg!r}: not a photo file, a CDLI P-number or an eBL museum number (an eBL number is "
                         "written as eBL's URLs write it, e.g. K.7618 or BM.12345)")
    return "ebl", key


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _get(url: str, what: str) -> requests.Response:
    import requests
    host = urllib.parse.urlsplit(url).netloc
    wait = MIN_INTERVAL - (time.time() - _last.get(host, 0.0))
    if wait > 0:
        time.sleep(wait)
    _last[host] = time.time()
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=300)
    except requests.RequestException as e:
        raise FetchError(f"{what}: {url}: {e}") from e
    return r


def _log(home: Home, row: dict[str, Any]) -> None:
    home.fetch_log.parent.mkdir(parents=True, exist_ok=True)
    with open(home.fetch_log, "a", encoding="utf-8") as f:
        f.write(json.dumps({**row, "when": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")


def _cached(dst: Path, url: str) -> dict[str, Any] | None:
    """Return a hit for URL. Protect other sources even if only their provenance sidecar remains."""
    from cuneiform import provenance as Prov
    rec = Prov.read(dst)
    if rec is None:
        return None
    if rec.get("image_url") != url:
        if any(rec.get(k) for k in ("image_url", "original", "source")):
            raise FetchError(f"{dst}: a different source is recorded for this photo. Check the ID and its case, "
                             "or choose another --home.")
        return None
    if not dst.exists():
        return None
    sha1 = hashlib.sha1(dst.read_bytes()).hexdigest()
    if rec.get("sha1") and rec["sha1"] != sha1:
        raise FetchError(f"{dst} changed since it was fetched from {url} (SHA-1 {sha1}, recorded {rec['sha1']}); "
                         "delete it to fetch it again")
    return rec


def cdli_object_type(pnum: str) -> str:
    url = f"{cdli_base()}/artifacts/{int(pnum[1:])}.json"
    r = _get(url, f"{pnum} catalogue entry")
    if r.status_code != 200:
        raise FetchError(f"{pnum}: the CDLI catalogue entry {url} answered {r.status_code}; the view selection needs "
                         "its object type")
    d = r.json()
    d = d[0] if isinstance(d, list) and d else d
    at = (d or {}).get("artifact_type") or {}
    if not isinstance(at, dict) or "artifact_type" not in at:
        raise FetchError(f"{pnum}: {url} names no artifact_type")
    return (at.get("artifact_type") or "").strip().lower()


def fetch_cdli(home: Home, pnum: str) -> Photo:
    from cuneiform import provenance as Prov
    url = f"{cdli_base()}/dl/photo/{pnum}.jpg"
    dst = home.img / f"{pnum}.jpg"
    rec = _cached(dst, url)
    if rec is not None and rec.get("object_type") is not None:
        return Photo(pnum, "cdli", dst, url, rec.get("sha256") or _sha256(dst.read_bytes()), rec["object_type"],
                     "hit", rec)
    otype = cdli_object_type(pnum)
    if rec is None:
        r = _get(url, f"{pnum} photo")
        if r.status_code == 404:
            raise FetchError(f"{pnum}: CDLI has no photo ({url} answered 404)")
        if r.status_code != 200 or r.content[:2] != b"\xff\xd8":
            raise FetchError(f"{pnum}: {url} answered {r.status_code} {r.headers.get('content-type')}, not a JPEG")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_bytes(r.content)
        os.replace(tmp, dst)
        sha, cache = _sha256(r.content), "fetched"
        _log(home, {"id": pnum, "kind": "cdli", "url": url, "sha256": sha, "bytes": len(r.content)})
    else:
        sha, cache = rec.get("sha256") or _sha256(dst.read_bytes()), "hit"
    rec = Prov.record(dst, source="CDLI (Cuneiform Digital Library Initiative)", image_url=url,
                      page_url=f"{CDLI_DEFAULT}/artifacts/{int(pnum[1:])}",
                      sha256=sha, object_type=otype, fetched_by="cuneiform read (portable, I-335)")
    return Photo(pnum, "cdli", dst, url, sha, otype, cache, rec)


def _long_side(data: bytes) -> int:
    """The long side PIL reads from DATA's header (0: no header PIL reads, or a photo above its pixel limit: decoded in
    full), which picks the reduced decode (imaging.reencode)."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as pim:
            return max(pim.size)
    except Exception:                                   # noqa: BLE001  (not a header PIL reads: decode in full)
        return 0


def fetch_ebl(home: Home, key: str) -> Photo:
    from cuneiform import imaging as I
    from cuneiform import provenance as Prov
    url = f"{ebl_base()}/fragments/{urllib.parse.quote(key)}/photo"
    dst = home.img / f"{key}.jpg"
    rec = _cached(dst, url)
    if rec is not None:
        return Photo(key, "ebl", dst, url, _sha256(dst.read_bytes()), None, "hit", rec)
    r = _get(url, f"{key} photo")
    if r.status_code == 404:
        raise FetchError(f"{key}: eBL has no photo of this fragment ({url} answered 404; check the museum number "
                         "as eBL writes it, e.g. K.7618)")
    if r.status_code in (401, 403):
        raise FetchError(f"{key}: eBL serves this fragment's photo only to a logged-in account ({r.status_code}); the "
                         "portable reader does not log in to eBL. Download the photo by hand and read the file")
    if r.status_code != 200:
        raise FetchError(f"{key}: {url} answered {r.status_code}")
    served = r.content                                  # the bytes as received: decoded, hashed and recorded
    try:
        made = I.reencode(served, _long_side(served), EBL_MAX_SIDE, EBL_QUALITY)
    except ValueError as e:
        raise FetchError(f"{key}: could not encode the photo") from e
    if made is None:
        raise FetchError(f"{key}: {url} served {len(served)} bytes that are not an image OpenCV decodes")
    out, transform = made
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(out)
    os.replace(tmp, dst)
    sha = transform["output_sha256"]
    rec = Prov.record(dst, source="eBL (Electronic Babylonian Library)", image_url=url,
                      page_url=f"https://www.ebl.lmu.de/fragmentarium/{urllib.parse.quote(key)}",
                      sha256=sha, source_sha256=transform["source_sha256"], **{Prov.TRANSFORM_KEY: transform},
                      note=f"re-encoded at JPEG q{EBL_QUALITY}, long side at most {EBL_MAX_SIDE} px (as scripts/data/ebl_photos.py)", fetched_by="cuneiform read (portable, I-335)")
    _log(home, {"id": key, "kind": "ebl", "url": url, "sha256": transform["source_sha256"], "stored_sha256": sha,
                "bytes": len(served)})
    return Photo(key, "ebl", dst, url, sha, None, "fetched", rec)


def _local_record(dst: Path, data: bytes, sha256: str) -> dict[str, Any] | None:
    """An ATF credits this sidecar even when only the cached image needed restoring."""
    from cuneiform import provenance as Prov
    sidecar = Prov.sidecar_path(dst)
    rec = Prov.read(dst)
    if rec is None and not sidecar.exists() and not sidecar.is_symlink():
        return None
    if (rec is None or rec.get("source") != "local file" or rec.get("image_url") or rec.get("page_url")
            or rec.get("sha256") != sha256 or rec.get("sha1") != hashlib.sha1(data).hexdigest()):
        raise FetchError(f"{sidecar}: cannot verify local photo provenance. Check the cached photo and its "
                         "record together, or choose another --home.")
    return rec


def add_file(home: Home, path: str) -> Photo:
    import cv2
    import numpy as np
    from cuneiform import provenance as Prov
    src = Path(path).resolve()
    b = src.read_bytes()
    if cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) is None:
        raise FetchError(f"{src}: not an image OpenCV decodes")
    sha = _sha256(b)
    stem = re.sub(r"[^A-Za-z0-9_.,-]+", "_", src.stem).strip("_.") or "photo"
    pid = f"{stem}_{sha[:8]}"
    dst = home.img / f"{pid}.jpg"       # the cache's name; the bytes are the file's own (OpenCV reads by content)
    rec = _local_record(dst, b, sha)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dst.open("xb") as out:
            out.write(b)  # Preserve the decoded, hashed bytes even if the original changes.
    except FileExistsError:
        if _sha256(dst.read_bytes()) != sha:
            raise FetchError(f"{dst} exists and is not {src}") from None
        cache = "hit"
    else:
        cache = "copied"
        _log(home, {"id": pid, "kind": "file", "url": src.as_uri(), "sha256": sha, "bytes": len(b)})
    if rec is None:  # A concurrent importer may have written a record since the preflight.
        rec = _local_record(dst, b, sha) or Prov.record(
            dst, source="local file", image_url=None, page_url=None, original=str(src), sha256=sha,
            fetched_by="cuneiform read (portable, I-335)")
    return Photo(pid, "file", dst, None, sha, None, cache, rec, original=str(src))


def fetch(home: Home, arg: str) -> Photo:
    kind, key = classify(arg)
    if kind == "file":
        return add_file(home, key)
    if kind == "cdli":
        return fetch_cdli(home, key)
    return fetch_ebl(home, key)
