"""Which photo a read's boxes and sign positions were saved against, and whether a photo at hand is that photo (I-544,
I-705): the one rule the release builder (cuneiform.release) and the local viewer (tools/viewer) place positions by.

Proof is an exact hash of the photo's bytes, from the read's own record:
  - the prediction's "image" block (imaging.load_photo, written by every live read since I-705: the SHA-256 of the
    bytes the reader decoded; an older block may give a SHA-1), else
  - for a read of a saved crop set that is still the set it read (faces.json's SHA-1 is config.json crop_route's
    manifest_sha1), the SHA-1 of the photo each tablet's crops were cut from (the edge set's edges.json photo_sha1;
    a read since I-705 records that edges.json's SHA-1 too, crop_route edges_sha1, and a changed one stops).
A folder, a size, a file's name or its path is never proof: the same name may hold other bytes. No proof: no
positions (the text stays). The same holds for the saved files a read used besides the photo: a saved crop and a
detector box file carry the read's marks only when the prediction's input record (INPUTS_KEY) names their bytes.

A page that loads the photo from its source (a release, the viewer's browser mode) shows the source's bytes, which
are not always the copy read: eBL photos are decoded at reduced size, resized and re-encoded before reading. Positions
proven on the copy read go on the served photo only when it is that copy (the same SHA-256), or when the copy's
provenance sidecar records the transform from exactly those served bytes to exactly the copy (TRANSFORM_KEY,
transform_links) and the page can check the bytes it receives against that source hash; otherwise the served photo
is a reference only (served_photo_carries_positions)."""
from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from cuneiform import edges as EG
from cuneiform import facecrops as FC
from cuneiform import provenance as PROV
from cuneiform.errors import StaleArtifactError


def facts(b: bytes) -> dict[str, Any]:
    """The hashes a record may name a photo by, of its bytes B: {sha1, sha256, bytes}."""
    return {"sha1": hashlib.sha1(b).hexdigest(), "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}


_FACTS: dict[tuple[str, int, int], dict[str, Any]] = {}
_FACTS_LOCK = threading.Lock()


def file_facts(p: Path, b: bytes | None = None, stat: tuple[int, int] | None = None) -> dict[str, Any]:
    """facts() of the photo file P, with its width and height from the header (the raw header: an EXIF-rotated
    photo's may be the decoded size swapped): of its bytes B when the caller has just read them (so the hashes are of
    the bytes it decodes; STAT: (mtime_ns, size) the caller took before reading them), else read now. Kept per file,
    size and modification time for the process (a few hundred bytes each; a same-size replacement that keeps the old
    modification time is not seen): the viewer asks again on every view."""
    if stat is None:
        st = p.stat()
        stat = (st.st_mtime_ns, st.st_size)
    key = (str(p), *stat)
    with _FACTS_LOCK:
        hit = _FACTS.get(key)
    if hit is not None:
        return hit
    b = p.read_bytes() if b is None else b
    w, h = PROV.image_size(b)
    got = {**facts(b), "width": w, "height": h}
    with _FACTS_LOCK:
        if len(_FACTS) > 4096:
            _FACTS.clear()
        _FACTS[key] = got
    return got


def crop_folder(recorded: str, data: Path) -> Path | None:
    """The crop folder a run's crop route RECORDED: an absolute path as it is, a data/... path under the data root
    DATA (sign_positions.photo's rule for the run's detector folders); None for any other relative path."""
    p = Path(recorded)
    if p.is_absolute():
        return p
    return data / p.relative_to("data") if p.parts[:1] == ("data",) else None


def saved_crop_set(route: dict[str, Any] | None, data: Path) -> Path | None:
    """The folder of a saved crop ROUTE's set (config.json crop_route, route "saved"), when it is the set the read
    read: its faces.json's SHA-1 is the route's manifest_sha1. None when the route is not a saved one or names no
    folder or SHA-1 (nothing identifies the crops). A set whose faces.json is missing or has another SHA-1 stops
    (StaleArtifactError: the crops changed since the read)."""
    route = route or {}
    faces, want = route.get("faces_dir"), route.get("manifest_sha1")
    if route.get("route") != "saved" or not isinstance(faces, str) or not isinstance(want, str):
        return None
    folder = crop_folder(faces, data)
    if folder is None:
        return None
    mf = folder / FC.MANIFEST
    if not mf.is_file():
        raise StaleArtifactError(path=str(mf), reason="the crop set the read recorded has no faces.json here")
    got = hashlib.sha1(mf.read_bytes()).hexdigest()
    if got != want:
        raise StaleArtifactError(path=str(mf),
                                 reason=f"SHA-1 {got[:10]}, the read recorded {want[:10]}: not the crop set it read")
    return folder


def cut_from(route: dict[str, Any] | None, data: Path) -> dict[str, str] | None:
    """{id: SHA-1 of the photo its crops were cut from} of a saved crop ROUTE's set, when that set is the one read
    (saved_crop_set; a changed set stops) and its edge set records the photos (edges.json photo_sha1, I-259); else
    None (nothing proves which photo the crops came from). A read that recorded its edge set's SHA-1 (crop_route
    EDGES_SHA1_KEY, face_read since I-705) is held to it: an edges.json missing or of another SHA-1 stops
    (StaleArtifactError), as a changed faces.json does; a read before it trusts the edges.json found beside the set."""
    return photo_hashes(edge_set(route, data))


def photo_hashes(edges: dict[str, Any] | None) -> dict[str, str] | None:
    """{id: photo SHA-1} an edge set's parsed edges.json EDGES records (photo_sha1), None when it records none."""
    hashes = edges.get("photo_sha1") if edges is not None else None
    return {str(k): str(v) for k, v in hashes.items()} if isinstance(hashes, dict) else None


def edge_set(route: dict[str, Any] | None, data: Path) -> dict[str, Any] | None:
    """The edges.json beside a saved crop ROUTE's set, parsed, under cut_from's rules (the set the one read; the
    edges.json the one recorded, where recorded); None when there is none to read."""
    route = route or {}
    if route.get("route") != "saved" or not isinstance(route.get("faces_dir"), str):
        return None
    folder = crop_folder(route["faces_dir"], data)
    if folder is None or not (folder / FC.MANIFEST).is_file():
        return None
    folder = saved_crop_set(route, data)
    if folder is None:
        return None
    mf = edges_manifest(folder)
    want = route.get(EDGES_SHA1_KEY)
    if want is not None and not mf.is_file():
        raise StaleArtifactError(path=str(mf), reason="the edge set the read recorded has no edges.json here")
    if not mf.is_file():
        return None
    b = mf.read_bytes()                       # hashed and parsed from these same bytes
    got = hashlib.sha1(b).hexdigest()
    if want is not None and got != str(want).lower():
        raise StaleArtifactError(path=str(mf), reason=f"SHA-1 {got[:10]}, the read recorded {str(want)[:10]}: not "
                                                      "the edge set it read")
    got_json = json.loads(b.decode("utf-8"))
    return got_json if isinstance(got_json, dict) else None


# config.json crop_route's SHA-1 of the edges.json beside a saved crop set (EG.edges_dir), whose photo_sha1 proves the
# photo each tablet's crops were cut from (cut_from); recorded by face_read.crop_route since I-705, absent before.
EDGES_SHA1_KEY = "edges_sha1"


def edges_manifest(faces_dir: str | Path) -> Path:
    """The edges.json of the edge set beside the saved crop set FACES_DIR (edges.edges_dir)."""
    return Path(EG.edges_dir(faces_dir)) / FC.EDGE_MANIFEST


def edges_sha1(faces_dir: str | Path) -> dict[str, str]:
    """{EDGES_SHA1_KEY: SHA-1 of the edges.json beside the saved crop set FACES_DIR} for a read's crop_route, or {}
    when the set has no edge set (nothing to bind)."""
    mf = edges_manifest(faces_dir)
    return {EDGES_SHA1_KEY: hashlib.sha1(mf.read_bytes()).hexdigest()} if mf.is_file() else {}


def recorded_hash(pred: dict[str, Any]) -> tuple[str, str] | None:
    """(key, hash) the prediction's "image" block names its photo by: its sha256, else an older block's sha1; None
    when it has none."""
    img = pred.get("image")
    if isinstance(img, dict):
        for key in ("sha256", "sha1"):
            if isinstance(img.get(key), str) and img[key]:
                return key, str(img[key]).lower()
    return None


# A prediction's record of the saved files its read decoded or parsed, each by the SHA-256 of the very bytes used
# (face_read since I-705; a read before has none): {CROPS: {surface: a saved crop file (FACES_DIR, ENVELOPE_DIR)},
# DETECTOR: {surface: a detector box file (DETR_DIR, ENVELOPE_DETR_DIR)}}. Marks in a saved crop's pixels, and a
# detector's boxes, are drawn on a file only when its bytes have the recorded hash (input_proven).
INPUTS_KEY = "input_sha256"
CROPS, DETECTOR = "crops", "detector"
# config.json crop_route[INPUTS_KEY] = INPUTS_VERSION: the read writes the record above into every prediction (face_read
# since I-705); a prediction of such a read without its hash for a file is never drawn on (no legacy proof)
INPUTS_VERSION = 1


def records_inputs(route: dict[str, Any] | None) -> bool:
    """Whether a read's crop ROUTE (config.json crop_route) says its predictions carry the input record."""
    return bool(isinstance(route, dict) and route.get(INPUTS_KEY) == INPUTS_VERSION)


def recorded_input(pred: dict[str, Any], kind: str, surface: str) -> str | None:
    """The SHA-256 PRED's input record (INPUTS_KEY) gives for SURFACE's file of KIND (CROPS, DETECTOR), lower case;
    None when it records none."""
    rec = pred.get(INPUTS_KEY)
    files = rec.get(kind) if isinstance(rec, dict) else None
    sha = files.get(surface) if isinstance(files, dict) else None
    if isinstance(sha, str) and sha:
        return str(sha).lower()
    return None


def input_proven(pred: dict[str, Any], kind: str, surface: str, sha256: str) -> bool | None:
    """Whether the file of KIND for SURFACE whose bytes have SHA256 is the one PRED's read used: True (the recorded
    hash), False (the record names other bytes), None (no record: a read before I-705, or a file it did not use)."""
    want = recorded_input(pred, kind, surface)
    return None if want is None else want == sha256.lower()


def read_this_photo(pid: str, pred: dict[str, Any], cuts: dict[str, str] | None, got: dict[str, Any]) -> bool | None:
    """Whether PRED's read is recorded, by exact hash, as having read the photo whose hashes are GOT (facts): the hash
    in the prediction's "image" block; else, for a saved crop set that is the one read, the SHA-1 of the photo the
    tablet's crops were cut from (CUTS: cut_from). True: its boxes and sign positions may be placed on the photo;
    False: the record names another photo; None: nothing records which photo it read."""
    rec = recorded_hash(pred)
    if rec is not None:
        return rec[1] == str(got[rec[0]]).lower()
    if cuts is not None and pid in cuts:
        return cuts[pid].lower() == str(got["sha1"]).lower()
    return None


def mismatch(pred: dict[str, Any], got: dict[str, Any] | None) -> dict[str, Any] | None:
    """PRED's "image" block against the facts GOT (file_facts) of the photo at hand: None when they agree or when
    either is missing (a read made before the block records no photo here); otherwise {'fields', 'run', 'local',
    'message'}, the message saying that the read's crops and sign positions are not placed on this photo."""
    rec = recorded_hash(pred)
    if rec is None or got is None or got.get(rec[0]) is None:
        return None
    key, want = rec
    if str(got[key]).lower() == want:
        return None
    img = pred["image"]
    keys = (key, "width", "height")

    def desc(d: dict[str, Any]) -> str:
        sz = f"{d.get('width')}×{d.get('height')}" if d.get("width") else "size unknown"
        return f"{key} {str(d.get(key) or '?')[:10]}, {sz}"
    return {"fields": [key], "run": {k: img.get(k) for k in keys}, "local": {k: got.get(k) for k in keys},
            "message": f"This run read another photo ({desc(img)}) than the one shown here ({desc(got)}): its crops "
                       "and sign positions are not drawn."}


# The provenance sidecar key (cuneiform.provenance, <copy>.prov.json) under which a fetcher that does not keep the
# source's bytes as served records how it made the copy read (I-705; the record: transform_links; the writer:
# provenance.transform_record).
TRANSFORM_KEY = PROV.TRANSFORM_KEY
TRANSFORM_VERSION = PROV.TRANSFORM_VERSION
_SOURCE_FIELDS = ("source_bytes", "source_width", "source_height")
_OUTPUT_FIELDS = (("output_bytes", "bytes"), ("output_width", "width"), ("output_height", "height"))


def _sha256_hex(x: object) -> str | None:
    s = x.lower() if isinstance(x, str) else ""
    return s if len(s) == 64 and all(c in "0123456789abcdef" for c in s) else None


def _count(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def transform_links(rec: dict[str, Any] | None, source_sha256: str | None, got: dict[str, Any],
                    max_side: int = 0) -> bool:
    """Whether the provenance record REC of the copy read (whose facts are GOT: file_facts) records, as TRANSFORM_KEY,
    the transform that made exactly that copy from exactly the source bytes SOURCE_SHA256 (the source's served hash):
    version TRANSFORM_VERSION; its source_sha256 the served hash; its output_sha256, output_bytes, output_width and
    output_height the copy's own; source_bytes (the record's own source_bytes, when it has one), source_width and
    source_height recorded; steps that start with a decode and end with an encode, each naming its op; and the copy's
    size exactly the size a page scales the served photo to (kept_size with MAX_SIDE, the published photo_max_side),
    so a page that checks the photo it receives places the positions where they were read. A note, a source name or a
    size alone is never such a record. (An EXIF rotation of a square photo keeps its size: the record's decode step
    should say how orientation was handled; the check cannot see it.)

    The record a fetcher writes beside the other sidecar fields, all of it measured on the bytes it handled:
      "transform": {"version": 1,
                    "source_sha256": the SHA-256 of the bytes the source served, as received,
                    "source_bytes": their length, "source_width", "source_height": their image header's size,
                    "steps": [{"op": "decode", "library": "opencv 4.10.0", "reduced": 1, 2, 4 or 8,
                               "orientation": "ignored" or "applied"},
                              {"op": "resize", "method": "INTER_AREA", "long_side": 2400}   (only when resized:
                               the copy must be the served photo at photosrc.max_side, as the page scales it),
                              {"op": "encode", "format": "jpeg", "quality": 92, "library": "opencv 4.10.0"}],
                    "output_sha256": the SHA-256 of the copy as written, "output_bytes": its length,
                    "output_width", "output_height": its header's size}
    The eBL fetchers write it since 2026-12-17 (imaging.reencode: cuneiform.portable.photos fetch_ebl,
    cuneiform.ebl_photo_fetch); copies made before have no record and stay references only. Their reduced decode
    rounds its size up, so a copy of a photo decoded at 1/2 to 1/8 (a long side of 4,800 px or more) can be a pixel
    off kept_size and is a reference only too; so is a copy whose decode applied an EXIF rotation (its size is the
    header's turned)."""
    t = (rec or {}).get(TRANSFORM_KEY)
    want = _sha256_hex(source_sha256)
    if not isinstance(t, dict) or t.get("version") != TRANSFORM_VERSION or want is None:
        return False
    if _sha256_hex(t.get("source_sha256")) != want or _sha256_hex(t.get("output_sha256")) != str(got["sha256"]).lower():
        return False
    if not all(_count(t.get(k)) for k in _SOURCE_FIELDS) or any(t.get(k) != got.get(g) for k, g in _OUTPUT_FIELDS):
        return False
    steps = t.get("steps")
    ops = [x.get("op") for x in steps if isinstance(x, dict)] if isinstance(steps, list) else []
    return ((rec or {}).get("source_bytes") in (None, t["source_bytes"])     # the size published as photo_bytes
            and len(ops) == len(steps or []) and all(isinstance(o, str) for o in ops)
            and ops[:1] == ["decode"] and ops[-1:] == ["encode"]
            and (t["output_width"], t["output_height"]) == kept_size((t["source_width"], t["source_height"]), max_side))


def js_round(x: float) -> int:
    """X rounded as JavaScript's Math.round rounds it: to the nearest integer, a half up toward +inf (2.5 -> 3,
    1800.5 -> 1801), where Python's round() takes a half to the even integer (2.5 -> 2). x - floor(x) is exact for
    every double, so no float error moves a tie."""
    r = math.floor(x)
    return r + 1 if x - r >= 0.5 else r


def kept_size(size: tuple[int, int], max_side: int) -> tuple[int, int]:
    """SIZE [W, H] of a served photo as a page scales it to the size read: the long side at most MAX_SIDE (0: as
    served), each side times MAX_SIDE / the long side and rounded as the Explorer's photo check rounds it (keptSize,
    Math.round: a half up, js_round), so the same served size gives the same size here and in the browser."""
    w, h = size
    long = max(w, h)
    if not max_side or long <= max_side:
        return w, h
    s = max_side / long
    return js_round(w * s), js_round(h * s)


def served_photo_carries_positions(got: dict[str, Any], rec: dict[str, Any] | None, served_sha256: str | None,
                                   checkable: bool, max_side: int = 0) -> bool:
    """Whether positions proven on the copy read (facts GOT: file_facts; read_this_photo True) may be placed on the
    photo a page loads from its source, whose SHA-256 as served is SERVED_SHA256 (photosrc.served_sha256; None when not
    recorded): the served photo is that copy (the same SHA-256); or REC, the copy's provenance record, links the two
    (transform_links, with MAX_SIDE the long side the page scales the served photo to: photosrc.max_side) and the page
    can check the bytes it receives against SERVED_SHA256 (CHECKABLE: the source lets the browser read them,
    photosrc.SOURCE_CORS). Otherwise the served photo is a reference only."""
    served = _sha256_hex(served_sha256)
    if served is not None and served == str(got["sha256"]).lower():
        return True
    return bool(checkable) and transform_links(rec, served, got, max_side)


POSITION_FRAME = "position_frame"


def display_points(line: dict[str, Any]) -> tuple[str, list[list[float]] | None]:
    """The converted frame and display positions, shared by sign_positions and the saved-crop proof."""
    if POSITION_FRAME not in line:
        raise ValueError("sign positions of an unconverted line: convert it with sign_positions.raw() or photo()")
    return cast("str", line[POSITION_FRAME]), cast("list[list[float]] | None", line["display_xy"])


# Set-level proof for a read made before its predictions recorded its saved crops' bytes (INPUTS_KEY; coordinator
# 2026-12-17 08:03): why legacy_crop_proof refuses it (the viewer words each: viewer_images.LEGACY_NOTES)
LEGACY_MISSING, LEGACY_PHOTO, LEGACY_GEOMETRY = "missing", "photo", "geometry"


@dataclass(frozen=True)
class LegacyEvidence:
    """What the viewer holds on one face of a read without crop hashes: the tablet PID and FACE, its display LINES
    (sign_positions converted), PLACED (the photo shown is proven by the read's record: read_this_photo True), and of
    its saved crop set (the one read: saved_crop_set) the photo hashes CUTS and parsed EDGES of its edge set (edge_set)
    and NEW_READS (records_inputs of its crop route)."""
    pid: str
    face: str
    lines: list[dict[str, Any]]
    placed: bool
    cuts: dict[str, str] | None
    edges: dict[str, Any] | None
    new_reads: bool


def legacy_crop_proof(pred: dict[str, Any], ev: LegacyEvidence, size: tuple[int, int],  # strict-ok: unused-symbol tools/viewer/viewer_images.py draws by it
                      box_file: Path | None) -> str | None:
    """None when a read with no hash for its saved crop of EV.face (input_proven None) may draw its positions on that
    crop, of SIZE [W, H], by set-level proof; else why not. All of: the read is not one that writes the record (its
    crop route does not say so and PRED has none: a missing hash is then never excused, LEGACY_MISSING); the crop
    set is the one read (checked by the caller); the photo shown is proven by that set's edge record (edges.json
    photo_sha1, held to edges_sha1 where recorded) and PRED names no photo of its own (LEGACY_PHOTO); the crop's size
    is every size recorded for the face read (recorded_sizes; BOX_FILE: its detector box file when the read was
    scaled by it), at least one, with every position inside the crop (LEGACY_GEOMETRY). The page labels it legacy."""
    if ev.new_reads or INPUTS_KEY in pred:
        return LEGACY_MISSING
    if not (ev.placed and recorded_hash(pred) is None and ev.pid in (ev.cuts or {})):
        return LEGACY_PHOTO
    w, h = size
    pts = [p for L in ev.lines if L.get("xy_frame") == "face" and L.get("surface", "obverse") == ev.face
           for p in (display_points(L)[1] or [])]
    if recorded_sizes(ev.edges, ev.pid, ev.face, box_file) != {(w, h)}:
        return LEGACY_GEOMETRY
    return None if all(0 <= p[0] <= w and 0 <= p[1] <= h for p in pts) else LEGACY_GEOMETRY


def recorded_sizes(edges: dict[str, Any] | None, pid: str, face: str, box_file: Path | None) -> set[tuple[int, int]]:
    """The sizes recorded for PID's FACE crop as read: the obverse size its edge strips were cut beside (EDGES, the
    parsed edges.json, each strip's obverse_size) and the size in BOX_FILE, the face's detector box file for a read
    scaled by the detector (reader ...:detr: the read stopped unless the detector saw a crop of exactly the face's
    size). Geometry only: a box file is never proof of identity (the viewer's DETR boxes are hash-only)."""
    sizes: set[tuple[int, int]] = set()
    entry = ((edges or {}).get("tablets") or {}).get(pid) if face == "obverse" else None
    for e in (entry.values() if isinstance(entry, dict) else ()):
        sz = e.get("obverse_size") if isinstance(e, dict) else None
        if isinstance(sz, list) and len(sz) == 2 and all(isinstance(v, int) for v in sz):
            sizes.add((int(sz[0]), int(sz[1])))
    if box_file is not None:
        try:
            j = json.loads(box_file.read_text(encoding="utf-8"))
            sizes.add((int(j["width"]), int(j["height"])))
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return sizes
