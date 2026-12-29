"""CDLI (cdli.earth) client: artifacts, inscriptions (ATF), revision history, images,
update events.

Discovered API behaviour (Nov 2026), see notebook/FINDINGS.md:
  * /artifacts/{id}.json                 artifact metadata (list of one dict)
  * /artifacts/{id}/inscription          302 -> /inscriptions/{rev} (latest revision)
  * /inscriptions/{rev}.json             {'atf', 'transliteration', ...} (no dates)
  * /inscriptions/{rev} (HTML)           "Update made on YYYY-MM-DD at ... by NAME"
  * /artifacts/{id} (HTML)               links to every /inscriptions/{rev} (history)
  * /update-events.json?page=N&limit=100 newest first; update_type in {atf, artifact, ...}
  * /update-events/{id} (HTML)           date + table of (artifact, revision)
  * /dl/photo/P######.jpg, /dl/lineart/P######_l.jpg  images (404 if absent)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import requests

from . import http

if TYPE_CHECKING:
    from os import PathLike

BASE = "https://cdli.earth"


def pnum(pid: int | str) -> str:
    return f"P{int(str(pid).lstrip('P')):06d}"


def pint(pid: int | str) -> int:
    return int(str(pid).lstrip("P"))


def artifact(pid: int | str) -> dict[str, Any] | None:
    t = http.get(f"{BASE}/artifacts/{pint(pid)}.json")
    if not t:
        return None
    d = json.loads(t)
    return d[0] if isinstance(d, list) and d else None


def latest_inscription_id(pid: int | str) -> int | None:
    """Follow the /inscription redirect without downloading HTML."""
    key = f"{BASE}/artifacts/{pint(pid)}/inscription#redirect"
    p = http.cache_path(key, None, ".txt")
    if p.exists():
        v = p.read_text(encoding="utf-8").strip()
        return int(v) if v else None
    http._throttle(BASE + "/")
    r = http._session.head(f"{BASE}/artifacts/{pint(pid)}/inscription",
                           allow_redirects=False, timeout=60)
    loc = r.headers.get("Location", "")
    m = re.search(r"/inscriptions/(\d+)", loc)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(m.group(1) if m else "", encoding="utf-8")
    return int(m.group(1)) if m else None


def inscription(rev: int) -> dict[str, Any] | None:
    t = http.get(f"{BASE}/inscriptions/{rev}.json")
    if not t:
        return None
    d = json.loads(t)
    return d[0] if isinstance(d, list) and d else None


IMAGE_KINDS = {
    "photo": "/dl/photo/{p}.jpg",
    "photo_d": "/dl/photo/{p}_d.jpg",
    "photo_e": "/dl/photo/{p}_e.jpg",
    "lineart": "/dl/lineart/{p}_l.jpg",
    "lineart_d": "/dl/lineart/{p}_ld.jpg",
}


def image(pid: int | str, kind: str = "photo") -> bytes | None:
    url = BASE + IMAGE_KINDS[kind].format(p=pnum(pid))
    try:
        b = http.get(url, binary=True, timeout=120)
    except (RuntimeError, requests.HTTPError):
        return None
    if b and b[:2] == b"\xff\xd8":  # JPEG magic
        return b
    return None


def photo_outcome(status_code: int | None, content: bytes | None, error: str = "") -> str:
    """"ok" when a /dl/photo response is a JPEG, else why it is not one: "http 404" (CDLI has no main photo; FINDINGS
    §86 item 60: many such tablets have only a detail photo, _d), "http <code>", "not a JPEG", or "error <name>" for a
    request that raised (timeout, connection), "truncated JPEG (no end marker)" for a body cut short."""
    if error:
        return f"error {error}"
    if status_code != 200:
        return f"http {status_code}"
    if not (content and content[:2] == b"\xff\xd8"):
        return "not a JPEG"
    # a body cut short still starts like a JPEG (IDEAS I-300: 104 of 1,077 Ur III main photos ended without the end
    # marker, the same 104 again on a second GET, so CDLI serves them cut short; 102 were unreadable and 2 decoded in
    # part); every photo held in data/train_* and data/ext/ebl_photos* on 2026-12-02 (~115k) has it in its last 4 KB
    return "ok" if b"\xff\xd9" in content[-4096:] else "truncated JPEG (no end marker)"


class FetchLog:
    """Every photo a bulk collector asked for and did not get, with the reason (rule 4: a failed download is never
    dropped silently). FINDINGS §86 item 60: collect_ur3_photos.py dropped 718 Ur III tablets this way with no record,
    409 of them Garšana (CUNES) tablets whose main photo is a 404. Thread-safe; save() writes `path` as JSON lines
    {"pid", "reason"} (sorted, replacing the file: it lists the failures of this run) and returns a one-line summary."""

    def __init__(self, path: str | PathLike[str]) -> None:
        import threading
        from pathlib import Path
        self.path, self.rows, self._lock = Path(path), {}, threading.Lock()

    def fail(self, pid: str, reason: str) -> None:
        with self._lock:
            self.rows[pid] = reason

    def counts(self) -> dict[str, int]:
        from collections import Counter
        return dict(Counter(self.rows.values()).most_common())

    def save(self) -> str:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(json.dumps({"pid": p, "reason": r}) + "\n" for p, r in sorted(self.rows.items())),
                             encoding="utf-8")
        return f"{len(self.rows)} photos not fetched {self.counts()} (listed in {self.path})"


def update_events(page: int, limit: int = 100) -> list[dict[str, Any]]:
    t = http.get(f"{BASE}/update-events.json?page={page}&limit={limit}",
                 cache=True)
    return json.loads(t) if t else []


_UE_DATE = re.compile(r"on (\d{4}-\d{2}-\d{2}) at")


def update_event_detail(eid: int) -> dict[str, Any]:
    t = http.get(f"{BASE}/update-events/{eid}") or ""
    m = _UE_DATE.search(re.sub(r"<[^>]+>", " ", t[:20000]))
    arts = [int(x) for x in re.findall(r'href="/artifacts/(\d+)"', t)]
    revs = [int(x) for x in re.findall(r'href="/inscriptions/(\d+)"', t)]
    kind = "atf" if "Transliteration update" in t else ("artifact" if "metadata update" in t else "other")
    return {"id": eid, "date": m.group(1) if m else None, "kind": kind,
            "artifacts": sorted(set(arts)), "revisions": sorted(set(revs))}


@dataclass
class Text:
    pid: str
    rev: int
    atf: str
    designation: str = ""


def text(pid: int | str) -> Text | None:
    rev = latest_inscription_id(pid)
    if not rev:
        return None
    d = inscription(rev)
    if not d or not d.get("atf"):
        return None
    return Text(pnum(pid), rev, d["atf"], (d.get("artifact") or {}).get("designation", ""))
