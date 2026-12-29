"""Source-agnostic image provenance: where a tablet image came from and whom to credit.

Each image may carry a JSON sidecar `<image>.prov.json` (e.g. `P100005.jpg.prov.json`):

  {"source": "CDLI",                     short name of where we got it (CDLI, British Museum, eBL, local scan)
   "image_url": "https://...",           the original image, for loading from source instead of re-hosting
   "page_url": "https://...",            human page for the object / image
   "credit": "Penn Museum, ...",         holder / rights text
   "licence": "...",                     licence or attribution text, if stated
   "retrieved": "2026-11-22T10:00:00",   when we downloaded it (file mtime for inferred records)
   "sha1": "...", "width": 1200, "height": 2400,
   "inferred": false}                    true = reconstructed after the fact, not captured at download

  record(path, **fields)  compute sha1 + size and write the sidecar
  get(path)               read the sidecar, or infer a record from the registered path rules
  credit_line(rec)        "Photo © {credit} · via {source} · {licence}", missing parts omitted; an
                          inferred record gives "Photo via {source}" only

New sources are one inference rule each: `@rule(r"regex on the posix path")` over a function
`(path, match, network) -> dict | None`. The shipped rule covers CDLI-layout files
(data/img/P######.jpg, data/{train_ur3,train_ob,target_ur3,train_ob_lineart}/photos/P######.jpg).

Network lookups (the CDLI artifact JSON, for the holder when no manifest names it) only happen
with network=True; by default `get()` reads manifests and the on-disk HTTP cache only.
Standard library only (cuneiform.cdli / http are imported lazily, for network=True).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import time
from functools import lru_cache
from pathlib import Path
from typing import Protocol, TYPE_CHECKING

from cuneiform.paths import job_output as JO

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

FIELDS = ("source", "image_url", "page_url", "credit", "licence", "retrieved",
          "sha1", "width", "height", "inferred")
SUFFIX = ".prov.json"

class Rule(Protocol):
    """An inference rule (see the module doc): (path, its pattern's match, network allowed) -> a record or None."""
    __name__: str

    def __call__(self, path: Path, m: re.Match[str], network: bool, /) -> dict[str, Any] | None: ...
RULES: list[tuple[str, re.Pattern[str], Rule]] = []


# ------------------------------------------------------------------ file facts

def sidecar_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    return p.with_name(p.name + SUFFIX)


def image_size(b: bytes) -> tuple[int | None, int | None]:
    """(width, height) of a JPEG or PNG from its header bytes; (None, None) if unknown."""
    if b[:8] == b"\x89PNG\r\n\x1a\n" and len(b) >= 24:
        w, h = struct.unpack(">II", b[16:24])
        return w, h
    if b[:2] != b"\xff\xd8":
        return None, None
    i, n = 2, len(b)
    while i + 4 <= n:
        if b[i] != 0xFF:
            i += 1
            continue
        m = b[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m == 0xD9:
            break
        seg = struct.unpack(">H", b[i + 2:i + 4])[0]
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC) and i + 9 <= n:
            h, w = struct.unpack(">HH", b[i + 5:i + 9])
            return w, h
        i += 2 + seg
    return None, None


HEADER_PREFIX = 1 << 20


def file_image_size(path: str | os.PathLike[str]) -> tuple[int, int] | None:
    """image_size of the JPEG or PNG at PATH from its header alone, never decoding pixels, so a scan beyond PIL's
    decompression-bomb limit keeps its size (I-689) while PIL's limit stays in force wherever pixels are decoded: the
    first HEADER_PREFIX bytes, then (a JPEG) the whole file when metadata segments push the frame header further;
    None for another format, a JPEG not opening FFD8FF, a PNG whose first chunk is not IHDR, a header that cannot be
    read or a zero size (read_size then asks PIL, as before)."""
    with Path(path).open("rb") as f:
        head = f.read(HEADER_PREFIX)
        if not (head[:3] == b"\xff\xd8\xff" or (head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR")):
            return None                         # another format, or a JPEG/PNG whose header PIL must judge
        w, h = image_size(head)
        if (w is None or h is None) and len(head) == HEADER_PREFIX and head[:2] == b"\xff\xd8":
            w, h = image_size(head + f.read())
    return (w, h) if w is not None and h is not None and w > 0 and h > 0 else None


#: The sidecar key under which a fetcher that does not keep the source's bytes as served records how it made the copy
#: (I-705): what photo_identity.transform_links reads, transform_record writes.
TRANSFORM_KEY = "transform"
TRANSFORM_VERSION = 1


def transform_record(source: bytes, steps: list[dict[str, Any]], output: bytes) -> dict[str, Any]:
    """The TRANSFORM_KEY record of a copy made from the bytes SOURCE, exactly as the source served them, into the bytes
    OUTPUT, exactly as written, by STEPS (decode ... encode, each naming its op and how it ran): the SHA-256, length
    and header size of each, measured here on those very bytes (photo_identity.transform_links checks it)."""
    sw, sh = image_size(source)
    ow, oh = image_size(output)
    return {"version": TRANSFORM_VERSION, "source_sha256": hashlib.sha256(source).hexdigest(),
            "source_bytes": len(source), "source_width": sw, "source_height": sh, "steps": steps,
            "output_sha256": hashlib.sha256(output).hexdigest(), "output_bytes": len(output),
            "output_width": ow, "output_height": oh}


@lru_cache(maxsize=512)
def _facts(path: str, mtime_ns: int, size: int) -> dict[str, Any]:
    b = Path(path).read_bytes()
    w, h = image_size(b)
    return {"sha1": hashlib.sha1(b).hexdigest(), "width": w, "height": h}


def file_facts(path: str | os.PathLike[str]) -> dict[str, Any]:
    """{'sha1', 'width', 'height'} of the file as it is now (cached on path, mtime and size)."""
    st = os.stat(path)
    return dict(_facts(str(Path(path).resolve()), st.st_mtime_ns, st.st_size))


def _iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t))


def _blank() -> dict[str, Any]:
    return dict.fromkeys(FIELDS)


# ------------------------------------------------------------------ record / get

def record(path: str | os.PathLike[str], **fields: object) -> dict[str, Any]:
    """Write `<path>.prov.json` with sha1/width/height of `path` plus `fields` (unknown keys are
    kept). `retrieved` defaults to now, `inferred` to False. Returns the record. Inside a GPU job a sidecar in its
    worktree outside data/ runs/ logs/ is refused (job_output.guard_output, IDEAS I-488)."""
    p = Path(path)
    JO.guard_output(sidecar_path(p))
    rec = _blank()
    rec.update(retrieved=_iso(time.time()), inferred=False)
    rec.update(fields)
    rec.update(file_facts(p))
    sp = sidecar_path(p)
    tmp = sp.with_name(sp.name + ".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, sp)
    return rec


def read(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """The sidecar of `path`, or None."""
    sp = sidecar_path(path)
    if not sp.exists():
        return None
    try:
        d = json.loads(sp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rec = _blank()
    rec.update(d if isinstance(d, dict) else {})
    return rec


def infer(path: str | os.PathLike[str], network: bool = False) -> dict[str, Any] | None:
    """Best-effort record from the first matching rule (inferred=True), or None."""
    p = Path(path)
    s = p.resolve().as_posix() if p.exists() else p.as_posix()
    for _, rx, fn in RULES:
        m = rx.search(s)
        if not m:
            continue
        got = fn(p, m, network)
        if got is None:
            continue
        rec = _blank()
        rec.update(got)
        rec["inferred"] = True
        if p.exists():
            rec.update(file_facts(p))
            if not rec.get("retrieved"):
                rec["retrieved"] = _iso(p.stat().st_mtime)
        return rec
    return None


def get(path: str | os.PathLike[str], network: bool = False) -> dict[str, Any] | None:
    """Sidecar record if there is one, else an inferred record, else (for an existing file) a
    record with only sha1/width/height and source None. None if nothing is known at all."""
    rec = read(path) or infer(path, network=network)
    if rec is None and Path(path).exists():
        rec = _blank()
        rec.update(file_facts(path), inferred=True)
    return rec


def credit_line(rec: dict[str, Any] | None) -> str:
    """Generic human-readable credit, e.g. 'Photo © Penn Museum · via CDLI · CC BY'.
    Missing parts are left out; never prints 'None'. A record reconstructed after the fact (inferred: its holder and
    licence taken from a catalogue, not from the source's caption or a record written at download) gives the source
    name only, e.g. 'Photo via CDLI' (I-694), so every output that credits a photo with this line (the release's
    photo_credit, the edition header's photo line, the local viewer) states only what was recorded."""
    rec = rec or {}

    def s(k: str) -> str:
        v = rec.get(k)
        return str(v).strip() if v not in (None, "") and str(v).strip() not in ("", "None") else ""

    credit, source, licence = ("", s("source"), "") if rec.get("inferred") else (s("credit"), s("source"), s("licence"))
    noun = "Line art" if str(rec.get("kind") or "").startswith("lineart") else "Photo"
    if licence and credit and (licence.lower() in credit.lower() or credit.lower() in licence.lower()):
        licence = ""  # same holder text twice
    parts = []
    if credit:
        parts.append(f"{noun} © {credit}")
    if source:
        parts.append(f"via {source}" if parts else f"{noun} via {source}")
    if licence:
        parts.append(licence)
    return " · ".join(parts) if parts else f"{noun}: source not recorded"


# ------------------------------------------------------------------ rule registry

def rule(pattern: str, name: str | None = None) -> Callable[[Rule], Rule]:
    """Decorator: register an inference rule for paths matching `pattern` (regex searched in
    the absolute posix path). The function gets (path, match, network) and returns a partial
    record dict, or None to let later rules try. Re-registering a name replaces it."""
    def deco(fn: Rule) -> Rule:
        register(pattern, fn, name)
        return fn
    return deco


def register(pattern: str, fn: Rule, name: str | None = None) -> None:
    name = name or fn.__name__
    RULES[:] = [r for r in RULES if r[0] != name]
    RULES.append((name, re.compile(pattern), fn))


def unregister(name: str) -> None:
    RULES[:] = [r for r in RULES if r[0] != name]


# ------------------------------------------------------------------ CDLI-layout rule

CDLI = "https://cdli.earth"
_CDLI_DIRS = {"img": "photo", "train_ur3/photos": "photo", "train_ob/photos": "photo",
              "target_ur3/photos": "photo", "train_ob_lineart/photos": "lineart"}
# cuneiform.cdli.IMAGE_KINDS (kept here so this module needs no third-party import)
_CDLI_KINDS = {"photo": "/dl/photo/{p}.jpg", "photo_d": "/dl/photo/{p}_d.jpg",
               "photo_e": "/dl/photo/{p}_e.jpg", "lineart": "/dl/lineart/{p}_l.jpg",
               "lineart_d": "/dl/lineart/{p}_ld.jpg"}
_CDLI_RX = (r"(?P<root>.*)/(?P<dir>" + "|".join(re.escape(d) for d in _CDLI_DIRS)
            + r")/(?P<pid>P\d{6})(?:_(?P<kind>[a-z_]+))?\.jpe?g$")


@lru_cache(maxsize=8)
def manifest_index(data_root: str) -> dict[str, dict[str, Any]]:
    """pid -> {collection, licence, licence_url} from data/manifest_*.jsonl and data/*/manifest.jsonl
    (only those three fields are kept)."""
    root = Path(data_root)
    out: dict[str, dict[str, Any]] = {}
    files = sorted(root.glob("manifest_*.jsonl")) + sorted(root.glob("*/manifest.jsonl"))
    for f in files:
        try:
            fh = open(f, encoding="utf-8")
        except OSError:
            continue
        with fh:
            for line in fh:
                if '"collection"' not in line and '"licence"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                pid = d.get("pid") or d.get("P")
                if not pid:
                    continue
                cur = out.setdefault(pid, {})
                for k in ("collection", "licence", "licence_url"):
                    if d.get(k) and not cur.get(k):
                        cur[k] = d[k]
    return out


def _cdli_artifact(pid: str, data_root: Path, network: bool) -> dict[str, Any] | None:
    """CDLI artifact JSON: from data_root/cache (no network) or via cuneiform.cdli (network)."""
    n = int(pid.lstrip("P"))
    url = f"{CDLI}/artifacts/{n}.json"
    if network:
        from . import cdli
        return cdli.artifact(pid)
    h = hashlib.sha1((url + repr([])).encode()).hexdigest()  # = http.cache_path(url)
    p = data_root / "cache" / h[:2] / (h + ".txt")
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d[0] if isinstance(d, list) and d else None


def cdli_holder(pid: str, data_root: Path, network: bool = False) -> dict[str, Any]:
    """{'credit', 'licence', 'licence_url'} for a P-number: manifests first, then the artifact JSON."""
    m = manifest_index(str(data_root)).get(pid, {})
    out = {"credit": m.get("collection"), "licence": m.get("licence"), "licence_url": m.get("licence_url")}
    if out["credit"]:
        return out
    a = _cdli_artifact(pid, data_root, network)
    coll = [c["collection"] for c in (a or {}).get("collections") or [] if c.get("collection")]
    if coll:
        c = coll[0]
        out["credit"] = c.get("collection")
        out["licence"] = out["licence"] or c.get("license_attribution") or c.get("license_comment")
        out["licence_url"] = out["licence_url"] or c.get("license_comment")
    return out


@rule(_CDLI_RX, name="cdli")
def cdli_rule(path: Path, m: re.Match[str], network: bool) -> dict[str, Any] | None:
    pid = m["pid"]
    kind = m["kind"] or _CDLI_DIRS[m["dir"]]
    if kind not in _CDLI_KINDS:
        return None  # e.g. _thumb: not a CDLI download
    rec = {"source": "CDLI", "kind": kind,
           "image_url": CDLI + _CDLI_KINDS[kind].format(p=pid),
           "page_url": f"{CDLI}/artifacts/{int(pid[1:])}"}
    h = cdli_holder(pid, Path(m["root"]), network)
    rec["credit"], rec["licence"] = h["credit"], h["licence"]
    if h.get("licence_url"):
        rec["licence_url"] = h["licence_url"]
    return rec
