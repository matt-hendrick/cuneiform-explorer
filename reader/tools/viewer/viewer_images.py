"""The run viewer's images and overlays (split from viewer_core, I-417): face crops, line bands and DETR boxes,
computed lazily and kept in small LRU caches; read-only like viewer_core, whose DATA, RUNS and photo lookups it
reads at call time (tests override them there).

A run's saved boxes and sign positions are drawn only on an image proven to be the one they were saved against
(I-705; cuneiform.photo_identity): on the photo, when the run's record names it by hash (its prediction's "image",
or the photo hash of the saved crop set it read); on a saved crop, when the crop set is still the one the run read
(faces.json's SHA-1 is its config's manifest_sha1) and the crop file's own bytes are those the run's prediction
records (photo_identity.INPUTS_KEY: face_read since I-705); DETR boxes, only from a box file and on a crop whose bytes
the prediction records the same way. A file's name, path or size is never proof. A record naming
another photo draws nothing on it, and so does a run recording no photo (before the "image" block, with no saved
crop set's photo hash), on the local photo (data/img) as on one fetched from its source, and so does a run that
records no hash of its saved crop or box files on those files: no exception for old runs.
Where proof is missing the image is shown without the run's marks and the page's note says why."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any
import hashlib
import json
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass

import photosrc as PH
import viewer_core as V

from cuneiform import facecrops as FC
from cuneiform import ondisk as OD
from cuneiform import photo_identity as PI
from cuneiform import predstore as PS
from cuneiform import provenance as PROV
from cuneiform import sign_positions as SP
from cuneiform.errors import StaleArtifactError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


# ------------------------------------------------------------------ images and overlays: lazy, bounded

class LRU[K, V]:
    def __init__(self, n: int):
        self.n, self.lock = n, threading.Lock()
        self.d: OrderedDict[K, V] = OrderedDict()

    def get(self, k: K, make: Callable[[], V]) -> V:
        with self.lock:
            if k in self.d:
                self.d.move_to_end(k)
                return self.d[k]
        v = make()
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            while len(self.d) > self.n:
                self.d.popitem(last=False)
        return v


_FACE_BOXES: LRU[tuple[str, str, int, int], dict[str, Any]] = LRU(256)   # (pid, file, mtime, size) -> photo_layout
# (pid, face, src, v, the source file's stat) -> (jpeg bytes, w, h)
_FACE_JPEG: LRU[tuple[Any, ...], tuple[bytes, int, int]] = LRU(24)
# (run, pid, the photo's, crop set's, config's and predictions' stats) -> overlay dict: a changed file is a new entry
_OVERLAY: LRU[tuple[Any, ...], dict[str, Any]] = LRU(256)
_LINESEG_LOCK = threading.Lock()  # lineseg keeps module-global state (_EXTENT)
MAX_SIDE = 1400


def _imaging():
    from cuneiform import imaging as I  # cv2 imported only when images are needed
    return I


class PhotoChanged(FileNotFoundError):
    """The photo on disk is no longer the one a page's marks were proven on (its version v, the SHA-256 prefix the
    overlay gave): the page must be drawn again."""


def version(facts: dict[str, Any]) -> str:
    """The version a page names the photo by (the first 16 hex digits of its SHA-256): /img/photo and /img/face serve
    only the bytes of that version."""
    return str(facts["sha256"])[:16]


def photo_bytes(pid: str, v: str | None) -> tuple[Path, bytes]:
    """The photo shown (photo_file) and its bytes, read once; with V, only if they are that version (PhotoChanged)."""
    p = V.photo_file(pid)
    b = p.read_bytes()
    if v is not None and hashlib.sha256(b).hexdigest()[:16] != v:
        raise PhotoChanged(f"the photo of {pid} changed since the page was drawn: reload the page")
    return p, b


def photo_layout(pid: str) -> dict[str, Any]:
    """{'size': [W, H], 'faces': {name: [x, y, w, h]}, 'facts', 'local', 'key'} of the photo shown (photo_file: local,
    else the source's): imaging.segment_faces on it, the hashes of the very bytes decoded (photo_identity.file_facts:
    what a run's record is checked against), whether it is the local photo (data/img) and the cache key (the file,
    its modification time and size). Cached per key (tiny)."""
    p = V.photo_file(pid)
    st = p.stat()
    key = (pid, str(p), st.st_mtime_ns, st.st_size)

    def make():
        import cv2
        import numpy as np
        I = _imaging()
        b = p.read_bytes()
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError(f"cannot read {p}")
        return {"size": [int(im.shape[1]), int(im.shape[0])],
                "faces": {f.name: [int(v) for v in f.box] for f in I.segment_faces(im)},
                "facts": PI.file_facts(p, b, (st.st_mtime_ns, st.st_size)), "local": p == V.photo_path(pid),
                "key": key}
    return _FACE_BOXES.get(key, make)


def face_boxes(pid: str) -> dict[str, Any]:
    return photo_layout(pid)["faces"]


_RUN_CROPS: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
_RUN_CROPS_LOCK = threading.Lock()
NO_CROPS: dict[str, Any] = {"folder": None, "why": None, "manifest": None, "cuts": None, "edges": None,
                            "new_reads": False, "key": None}


_CONFIGS: dict[str, tuple[tuple[int, int] | None, dict[str, Any] | None]] = {}


def _config(run: str) -> dict[str, Any] | None:
    """RUN's config.json, None when it has none or it cannot be read; kept per file stat (every overlay asks)."""
    p = V.existing_run_dir(run) / "config.json"
    st = _stat(p)
    hit = _CONFIGS.get(str(p))
    if hit is not None and st is not None and hit[0] == st:
        return hit[1]
    try:
        cfg = OD.RunConfig.read(p).as_dict()
    except (FileNotFoundError, ValueError):
        cfg = None
    if len(_CONFIGS) > 1024:
        _CONFIGS.clear()
    _CONFIGS[str(p)] = (st, cfg)
    return cfg


def _stat(p: Path | None) -> tuple[int, int] | None:
    try:
        st = p.stat() if p is not None else None
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size) if st is not None else None


def run_crops(run: str) -> dict[str, Any]:
    """RUN's saved crop set, checked (I-705): {"folder": the set it read (config.json crop_route; before crop_route,
    env FACES_DIR with faces_manifest_sha1), only while its faces.json is the one read (photo_identity.saved_crop_set);
    "why": the page's note when a recorded set is not used (changed since, or no SHA-1 recorded; None: no saved set),
    or when the edge set the run recorded (crop_route edges_sha1) has changed since; "manifest": that faces.json;
    "cuts": the photos its crops were cut from (photo_identity.cut_from; None when its edge set records none, cannot
    be read or is not the one recorded); "edges": that edge set's edges.json, parsed (photo_identity.edge_set);
    "new_reads": the route says its predictions carry the input record (photo_identity.records_inputs); "key": what
    the entry is kept by}. Kept per run until its config.json, the data root or the set's faces.json or edges.json
    changes."""
    d = V.existing_run_dir(run)
    cfg = _config(run)
    route = (cfg or {}).get("crop_route")
    if not isinstance(route, dict):
        fd = ((cfg or {}).get("env") or {}).get("FACES_DIR")
        route = {"route": "saved", "faces_dir": fd, "manifest_sha1": (cfg or {}).get("faces_manifest_sha1")} if fd else {}
    if route.get("route") != "saved":
        return dict(NO_CROPS)
    fd = route.get("faces_dir")
    folder = PI.crop_folder(fd, V.DATA) if isinstance(fd, str) else None
    mf = folder / FC.MANIFEST if folder is not None else None
    edges = PI.edges_manifest(folder) if folder is not None else None
    key = (str(V.DATA), repr(sorted(route.items())), _stat(mf), _stat(edges))
    with _RUN_CROPS_LOCK:
        hit = _RUN_CROPS.get(str(d))
    if hit is not None and hit[0] == key:
        return hit[1]
    got = {**NO_CROPS, "key": key, "new_reads": PI.records_inputs(route)}
    try:
        ok = PI.saved_crop_set(route, V.DATA)
    except StaleArtifactError:
        ok = None
        got["why"] = ("The crop set this run read has changed since the read (its faces.json is not the one "
                      "recorded): its face crops and sign positions are not drawn.")
    else:
        if ok is None:
            got["why"] = ("This run records no SHA-1 of the crop set it read: its face crops and sign positions are "
                          "not drawn.")
    if ok is not None:
        got.update(folder=ok, manifest=V.read_json(ok / FC.MANIFEST))
        try:
            got["edges"] = PI.edge_set(route, V.DATA)
            got["cuts"] = PI.photo_hashes(got["edges"])
        except StaleArtifactError:            # the edge set the run recorded (crop_route edges_sha1) changed since
            got["cuts"] = None
            got["why"] = ("The edge set this run read has changed since the read (its edges.json is not the one "
                          "recorded): nothing proves which photo its crops were cut from, so its positions are not "
                          "placed on the photo by that record.")
        except (ValueError, KeyError, OSError):                     # an edge set unreadable: no proof
            got["cuts"] = None
    with _RUN_CROPS_LOCK:
        _RUN_CROPS[str(d)] = (key, got)
    return got


def run_crop(run: str, pid: str, face: str) -> Path | None:
    """The face crop RUN actually read: the file its saved crop set's faces.json lists for PID's FACE, only while
    that set is the one the run read (run_crops: faces.json's SHA-1 is the recorded manifest_sha1; never a folder
    found by its name). None otherwise (no saved set, a changed set, a face the set does not hold)."""
    rc = run_crops(run)
    if rc["folder"] is None or face not in FC.SURFACES:
        return None
    try:
        present, _absent = FC.faces_of(rc["manifest"], rc["folder"], pid)
    except FC.FaceSetError:
        return None
    return present.get(face)


def photo_proof(run: str, pid: str, pred: dict[str, Any], facts: dict[str, Any]) -> bool | None:
    """Whether RUN's record proves the photo with FACTS (photo_layout's) is the one PID was read from
    (photo_identity.read_this_photo: its "image" hash, else its saved crop set's photo hash): True, False (another
    photo), None (no record)."""
    return PI.read_this_photo(pid, pred, run_crops(run)["cuts"], facts)


def _detr_files(run: str, pid: str, face: str) -> tuple[Path, Path] | None:
    """(the face crop DETR saw, its box file) as RUN's config.json records their folders (env FACES_DIR: the crops,
    DETR_DIR: the boxes, I-705: never a fixed folder), when both are on disk; None otherwise."""
    side = {"obverse": "o", "reverse": "r"}.get(face)
    env = (_config(run) or {}).get("env") or {}
    crops, boxes = env.get("FACES_DIR"), env.get("DETR_DIR")
    if side is None or not isinstance(crops, str) or not isinstance(boxes, str):
        return None
    cd, bd = PI.crop_folder(crops, V.DATA), PI.crop_folder(boxes, V.DATA)
    if cd is None or bd is None:
        return None
    c, b = cd / f"{V.safe(pid)}_{side}.jpg", bd / f"{V.safe(pid)}_{side}.json"
    return (c, b) if c.is_file() and b.is_file() else None


BOX_SRC = re.compile(r"^box:(\d+),(\d+),(\d+),(\d+)$")


def _crop_file(pid: str, face: str, src: str) -> Path:
    """The saved crop file face_image's SRC names (run:, detr:, dir:); FileNotFoundError when it is not there."""
    kind, _, name = src.partition(":")
    if kind == "run":
        p = run_crop(name, pid, face)
    elif kind == "detr":
        files = _detr_files(name, pid, face)
        p = files[0] if files is not None else None
    else:
        side = {"obverse": "o", "reverse": "r"}.get(face, "x")
        p = V.DATA / "ext" / "detr_in" / V.safe(name) / f"{V.safe(pid)}_{side}.jpg"
    if p is None or not p.exists():
        raise FileNotFoundError(f"{face}: no crop {src}")
    return p


def _decode(b: bytes, pid: str) -> Any:
    """The photo bytes B decoded as imaging.load decodes a file; ValueError when they are not an image."""
    import cv2
    import numpy as np
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"the photo of {pid} cannot be decoded")
    return im


def face_image(pid: str, face: str, src: str = "seg", v: str | None = None):
    """Face crop as (array BGR). src='seg': segment_faces + crop(pad 10) of the photo shown, as recog_infer/face_infer
    do; src='run:<RUN>': the saved crop RUN read (run_crop: only while its crop set is the one read);
    src='detr:<RUN>': the crop DETR saw as RUN records it (_detr_files); src='dir:<NAME>': the crop
    data/ext/detr_in/<NAME>/<pid>_<o|r>.jpg (an image only: no run's marks are placed on it); src='box:x,y,w,h': that
    region of the photo shown (a run's recorded crop, crops_on). A crop that is not there is FileNotFoundError: no
    other crop stands in for it. V: the version the page was drawn on (photo_bytes: box and seg are cut only from
    that version of the photo; run:, detr: and dir: crops are served only when the crop file's SHA-256 starts with
    V, the overlay's face "v", else PhotoChanged)."""
    I = _imaging()
    m = BOX_SRC.match(src)
    if m:
        x, y, w, h = (int(n) for n in m.groups())
        im = _decode(photo_bytes(pid, v)[1], pid)
        if w <= 0 or h <= 0 or x >= im.shape[1] or y >= im.shape[0]:
            raise ValueError(f"crop {src} is outside the {im.shape[1]}x{im.shape[0]} photo of {pid}")
        return im[y:y + h, x:x + w]
    if src.split(":", 1)[0] in ("run", "detr", "dir"):
        p = _crop_file(pid, face, src)
        if v is None:
            return I.load(p)
        b = p.read_bytes()                  # the version the page's marks were proven on, and only those bytes
        if hashlib.sha256(b).hexdigest()[:16] != v:
            raise PhotoChanged(f"the {face} crop of {pid} ({src}) changed since the page was drawn: reload the page")
        return _decode(b, pid)
    if src != "seg":
        raise ValueError(f"crop source {src!r}: seg, run:<run>, detr:<run>, dir:<name> or box:x,y,w,h")
    b = photo_bytes(pid, v)[1]
    boxes = face_boxes(pid)
    if face not in boxes:
        raise FileNotFoundError(face)
    return I.crop(_decode(b, pid), boxes[face])


def face_jpeg(pid: str, face: str, src: str = "seg", v: str | None = None) -> tuple[bytes, int, int]:
    """JPEG of a face crop, downscaled to MAX_SIDE; returns (bytes, original w, original h). Kept per source file
    state, so a file changed on disk is cut again (V: face_image's)."""
    kind = src.split(":", 1)[0]
    base = _crop_file(pid, face, src) if kind in ("run", "detr", "dir") else V.photo_file(pid)

    def make():
        import cv2
        im = face_image(pid, face, src, v)
        h, w = im.shape[:2]
        sc = min(1.0, MAX_SIDE / max(h, w))
        if sc < 1:
            im = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        _ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return buf.tobytes(), w, h
    return _FACE_JPEG.get((pid, face, src, v, str(base), _stat(base)), make)


def _detr_thr(reader: str) -> float:
    m = re.search(r"thr([0-9.]+)", reader or "")
    return float(m.group(1)) if m else 0.3


def detr_boxes(p: Path, thr: float, sha256: str) -> dict[str, Any] | None:
    """DETR boxes >= thr in the box file P (_detr_files), each with the (line, sign) slot detr_to_run.py gave it,
    parsed only from bytes whose SHA-256 is SHA256 (the run's record, photo_identity.INPUTS_KEY); None when P is
    missing or holds other bytes."""
    if not p.exists():
        return None
    b = p.read_bytes()
    if hashlib.sha256(b).hexdigest() != sha256.lower():
        return None
    j = json.loads(b.decode("utf-8"))
    boxes = [b for b in j["boxes"] if b[5] >= thr]
    slots = [None] * len(boxes)
    if len(boxes) >= 2:  # same grouping as 4bf3abaaa4:scripts/ext/detr_to_run.py (DBSCAN, lam .006, eps .35)
        import numpy as np
        from sklearn.cluster import DBSCAN
        arr = np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2] for b in boxes])
        s = np.mean([(b[2] + b[3]) / 2 for b in boxes])
        X = np.c_[arr[:, 0] / s * np.sqrt(0.006), arr[:, 1] / s]
        lab = DBSCAN(eps=0.35, min_samples=2).fit_predict(X)
        clusters = sorted({c for c in lab if c >= 0}, key=lambda c: arr[lab == c, 1].mean())
        for li, c in enumerate(clusters):
            idx = sorted(np.where(lab == c)[0], key=lambda i: arr[i, 0])
            for si, i in enumerate(idx):
                slots[i] = [li + 1, si]
    return {"w": j.get("width"), "h": j.get("height"),
            "boxes": [{"x": b[0], "y": b[1], "w": b[2], "h": b[3], "label": b[4],
                       "score": round(b[5], 3), "line": sl[0] if sl else None,
                       "sign": sl[1] if sl else None} for b, sl in zip(boxes, slots, strict=True)]}


def _display_lines(run: str, pid: str, pred: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """PRED's lines in photo coordinates where a profile fit on this read applies, else its raw emissions labelled
    raw (sign_positions.photo), and the page's notes on the frame: why positions are raw, or why a profile was
    refused (the raw emissions are drawn, labelled raw)."""
    folder = V.existing_run_dir(run)
    try:
        display = SP.photo(folder, V.DATA)
        profiled = display.read is not None and display.read.checkpoint_sha1 in SP.PROFILES
    except SP.ProfileMismatch as e:
        display, profiled = SP.Conversion(SP.RAW, None, note=f"position profile refused: {e}"), True
    lines = display.lines(pid, {**pred, "lines": pred.get("lines", [])}, viewer=True)
    if not profiled:            # a reader with no profile: the legend says the dots are raw emissions
        return lines, []
    raw = sorted({line[SP.RAW_REASON] for line in lines if SP.RAW_REASON in line})
    return lines, [f"Raw reader emissions ({r})." for r in raw]


def sign_paths(lines: list[dict[str, Any]], face: str, ox: float, oy: float, sc: float = 1.0, photo_only: bool = False) -> list[dict[str, Any]]:
    """The sign positions of FACE's predicted lines in face-crop pixels, in line order: a line in photo pixels (its
    xy_frame "photo", or none) at (x * sc - ox, y * sc - oy); a line already in the face crop's pixels (xy_frame
    "face": FACES_DIR crops) as it is, or left out with PHOTO_ONLY."""
    out = []
    for L in lines:
        frame, xy = SP.points(L)
        if L.get("surface", "obverse") != face or xy is None or len(xy) == 0:
            continue
        in_face = L.get("xy_frame") == "face"
        if in_face and photo_only:
            continue
        dx, dy, k_ = (0, 0, 1.0) if in_face else (ox, oy, sc)
        signs, confs = L.get("atf", "").split(), L.get("sign_conf") or []
        out.append({"label": str(L.get("label", "")), "frame": frame,
                    "pts": [{"x": round(x * k_ - dx, 1), "y": round(y * k_ - dy, 1),
                             "sign": signs[k] if k < len(signs) else "",
                             "conf": confs[k] if k < len(confs) else None,
                             **({"source": L["position_sources"][k]} if "position_sources" in L else {})}
                            for k, (x, y, *_rest) in enumerate(xy)]})
    return out


def read_size(pid: str, pred_raw: dict[str, Any], local: Path | None = None) -> list[int] | None:
    """[W, H] of the photo the run read: its recorded crops' photo size, else its "image" block's, else the local
    photo's (the photo the readers read, by its header), else None. LOCAL: viewer_core.photo_source's."""
    c = V.recorded_crops(pred_raw)
    if c is not None:
        return [int(v) for v in c["photo"]]
    img = pred_raw.get("image")
    if isinstance(img, dict) and isinstance(img.get("width"), int) and isinstance(img.get("height"), int):
        return [img["width"], img["height"]]                # the decoded photo the read recorded (I-705)
    p = V.photo_path(pid) if local is None else local
    if not p.is_file():
        return None
    if (size := PROV.file_image_size(p)) is not None:      # the header only, never a pixel decode (I-689)
        return list(size)
    from PIL import Image                                   # other formats, or a header the parser cannot read
    with Image.open(p) as im:
        return [int(v) for v in im.size]


def browser_photo(pid: str, pred_raw: dict[str, Any], local: Path | None = None) -> tuple[dict[str, Any] | None, str | None]:
    """PID's photo in photosrc's "browser" mode (IDEAS I-495: a page whose visitor's browser loads the photo from its
    source), as (record, None) or (None, why there is none). The record is what static/shared.js photoCheck needs:
    {url, source, kind, cors, read: [W, H], max_side, sha256 (as served, or None), page_url, credit}. LOCAL:
    viewer_core.photo_source's (its sidecar names the source)."""
    here = V.photo_path(pid) if local is None else local
    src = PH.choose(pid, here, "browser")
    if src is None:
        return None, "no public source is known for this photo (CDLI, eBL)"
    read = read_size(pid, pred_raw, local)
    if read is None:
        return None, "the size of the photo read was not recorded, so the photo cannot be checked"
    rec = V.photo_provenance(pid, local) or {}
    return {"url": src["url"], "source": src["source"], "kind": src["image_kind"], "cors": src["cors"], "read": read,
            "max_side": PH.max_side(src["source"]), "sha256": PH.served_sha256(rec, src["source"]),
            "page_url": V.web_url(rec.get("page_url")),
            "credit": PROV.credit_line({**rec, "source": rec.get("source") or src["source"]})}, None


def browser_tablet(run: str, pid: str) -> dict[str, Any]:
    """One tablet of RUN for a page in photosrc's "browser" mode (IDEAS I-495; I-529's release builder): its photo
    record (browser_photo, or why there is none), and, in the pixels of the photo read, as the viewer draws
    them: the run's recorded face boxes ({face: [x, y, w, h]}, None when not recorded), each face's sign positions
    ({face: [{label, pts: [{x, y, sign, conf}]}]}: lines in the photo's frame only) and each line's signs and
    confidences. Numbers only: colours and legends are the page's (static/shared.js). Marks only as the release
    places them (I-705): on a local copy the run's record proves it read (photo_proof True), and only when the photo
    the page loads is that copy or linked to it by a transform record the page can check
    (photo_identity.served_photo_carries_positions); none without a photo, without a local copy to check, without a
    record, or on another photo."""
    pred = PS.pred(V.existing_run_dir(run), V.safe(pid))
    photo, why = browser_photo(pid, pred)
    local = V.photo_path(pid)
    placed = False
    if photo is not None and local.is_file():
        facts = PI.file_facts(local)
        served = photo["sha256"] if photo["sha256"] is not None or photo["source"] != "CDLI" else facts["sha256"]
        placed = (photo_proof(run, pid, pred, facts) is True and PI.served_photo_carries_positions(
            facts, V.photo_provenance(pid), served, bool(photo["cors"]), photo["max_side"] or 0))
    crops = V.recorded_crops(pred) if placed else None
    lines, frame_notes = _display_lines(run, pid, pred)
    faces = sorted({L.get("surface", "obverse") for L in lines})
    return {"pid": pid, "photo": photo, "no_photo": why,
            "faces": V.crops_on(crops, crops["photo"])[0] if crops is not None else None,
            "position_notes": sorted({line["position_reason"] for line in lines if "position_reason" in line}) + frame_notes,
            "paths": {f: p for f in faces if placed and (p := sign_paths(lines, f, 0, 0, photo_only=True))},
            "lines": [{"surface": L.get("surface", "obverse"), "column": str(L.get("column", "0")),
                       "label": str(L.get("label", "")), "signs": str(L.get("atf", "")).split(),
                       "conf": L.get("sign_conf") or []} for L in lines]}


NOT_THIS_PHOTO = ("This run's record names another photo than the one shown (by its hash): its crops and sign "
                  "positions are not drawn.")
NO_DETR = ("This run records no detector folders whose box files fit its crops (config.json FACES_DIR and "
           "DETR_DIR): its DETR boxes are not drawn.")
FETCHED_UNPROVEN = ("No record shows that the photo shown, fetched from its source, is the one this run read: its crops "
                    "and sign positions are not drawn.")
CROP_UNRECORDED = ("This run records no hash of the saved crop files it read (a read before I-705), and its crop "
                   "set's edge record does not prove the photo shown: its sign positions in the crops' pixels are not "
                   "drawn.")
CROP_GEOMETRY = ("This run records no hash of the saved crop files it read (a read before I-705), and a crop's size is "
                 "not recorded, or not the size recorded, for the face it read, or a position lies outside it: its "
                 "sign positions in that crop's pixels are not drawn.")
CROP_MISSING = ("This run records the hashes of the saved crops it read, but none for this crop: its sign positions "
                "in that crop's pixels are not drawn.")
CROP_CHANGED = ("A saved crop file of this run is not the one it read (its SHA-256 is not the run's record): its sign "
                "positions in that crop's pixels are not drawn.")
LEGACY_NOTES = {PI.LEGACY_MISSING: CROP_MISSING, PI.LEGACY_PHOTO: CROP_UNRECORDED, PI.LEGACY_GEOMETRY: CROP_GEOMETRY}
DETR_UNRECORDED = ("This run records no hashes of the detector box files and crops it read: its DETR boxes are not "
                   "drawn.")
DETR_CHANGED = ("A detector box file or crop of this run is not the one it read (its SHA-256 is not the run's record): "
                "its DETR boxes are not drawn.")
UNPROVEN = ("No record of this run identifies the photo shown as the one it read (by its hash or its saved crop set's "
            "photo hash): its crops and sign positions are not drawn.")


def overlay(run: str, pid: str) -> dict[str, Any]:
    """The photo shown (photo_file: local first, else the source's) with each face's crop and marks: the run's
    recorded crops (face_infer "crops") with its sign positions when it recorded them; else DETR boxes (detr runs),
    the face model's sign positions (on the crop it read: run_crop, else segment_faces + pad 10), or approximate line
    bands (lineseg.segment(face, n)). The run's marks need proof that the image is the one they were saved against
    (module docstring; photo_proof, run_crop); without it the image is shown bare and the note says why.
    PhotoUnavailable when the source's photo cannot be had (the page says why)."""
    d = V.existing_run_dir(run)
    layout = photo_layout(pid)
    rc = run_crops(run)

    def make():
        pred = PS.pred(d, V.safe(pid))
        reader = pred.get("reader", "")
        kind = V.reader_kind(reader)
        lines, frame_notes = _display_lines(run, pid, pred)
        per_face: dict[str, list[str]] = {}
        for L in lines:
            per_face.setdefault(L.get("surface", "obverse"), []).append(str(L.get("label", "")))
        proof = PI.read_this_photo(pid, pred, rc["cuts"], layout["facts"])
        placed = proof is True                  # I-705: proof by hash only, on the local photo as on a fetched one
        notes: list[str | None] = []
        if proof is False:
            notes.append(NOT_THIS_PHOTO)
        elif not placed:
            notes.append(UNPROVEN if layout["local"] else FETCHED_UNPROVEN)
        rec = V.recorded_crops(pred) if placed else None
        crops, _sc, note = V.crops_on(rec, layout["size"]) if rec is not None else (None, 1.0, None)
        notes += [note, rc["why"]]
        reasons = sorted({line["position_reason"] for line in lines if "position_reason" in line})
        if reasons:
            notes.append("Some sign positions are unavailable (" + ", ".join(reasons) + ").")
        out = {"kind": kind, "faces": {}, "note": " ".join(filter(None, [*notes, *frame_notes])) or None,
               "photo": {"size": layout["size"], "faces": crops if crops is not None and crops else layout["faces"],
                         "v": version(layout["facts"])}}
        out["faces"], file_notes = _draw_faces(Marks(run, pid, kind, reader, lines, per_face, layout, crops, placed, pred))
        if kind == "detr" and not file_notes and not any(out["faces"][x].get("boxes") for x in out["faces"]):
            file_notes.append(NO_DETR)
        out["note"] = " ".join(filter(None, [out["note"], *file_notes])) or None
        return out
    return _OVERLAY.get((run, pid, layout["key"], rc["key"], _stat(d / "config.json"), PS.stamp(d),
                         _input_stats(run, pid)), make)


def _draw_faces(m: Marks) -> tuple[dict[str, Any], list[str]]:
    """({face: overlay entry} of the obverse and reverse (_face_marks), the notes of saved files not drawn on). A face
    whose marks fail says why on that face; the others are drawn."""
    faces: dict[str, Any] = {}
    notes: list[str] = []
    for face in ("obverse", "reverse"):
        f = {"src": "seg", "bands": None, "boxes": None, "paths": None, "approximate": True}
        try:
            fn = _face_marks(f, face, m)
            if fn is not None and fn not in notes:
                notes.append(fn)
        except V.PhotoUnavailable:
            raise
        except Exception as e:  # noqa: BLE001  (one face that fails says why on the page; the others are shown)
            import traceback
            traceback.print_exc()
            f.update(bands=None, boxes=None, paths=None, w=None,
                     error=f"this face's marks could not be drawn ({type(e).__name__}: {e})")
        faces[face] = f
    return faces, notes


def _input_stats(run: str, pid: str) -> tuple[Any, ...]:
    """The stats of the saved crop and box files RUN's overlay of PID may draw on (run_crop, _detr_files): part of the
    overlay's cache key, so a file replaced since is checked again against the run's record."""
    out: list[Any] = []
    for face in FC.SURFACES:
        try:
            files = (run_crop(run, pid, face), *(_detr_files(run, pid, face) or ()))
        except (KeyError, TypeError, ValueError, OSError):    # a malformed record: the face says why (_draw_faces)
            files = ()
        out += [_stat(p) for p in files]
    return tuple(out)


@dataclass(frozen=True)
class Marks:
    """What overlay draws a tablet's faces from: the run and tablet, its reader (and kind), its display lines (and
    their labels per face), the photo shown (photo_layout), the run's recorded crops on it (crops_on; None: not
    recorded, or not placed) and PLACED: the photo shown is proven to be the one the run read (overlay), so marks in
    its pixels may be drawn on it and on crops cut from it. Marks in a saved crop's pixels go only on that crop,
    verified (run_crop, _detr_files, and the file's bytes against PRED's input record, photo_identity.INPUTS_KEY),
    never on a crop cut from the photo shown."""
    run: str
    pid: str
    kind: str
    reader: str
    lines: list[dict[str, Any]]
    per_face: dict[str, Any]
    layout: dict[str, Any]
    crops: dict[str, Any] | None
    placed: bool
    pred: dict[str, Any]


def _face_marks(f: dict[str, Any], face: str, m: Marks) -> str | None:
    """Fill F (overlay's entry of FACE) with its crop and marks (Marks says what may be drawn where); returns the
    page's note when a saved crop or box file is not drawn on for want of proof (CROP_*, DETR_*), else None. A crop
    drawn from a saved file carries its version "v" (the first 16 hex digits of its SHA-256: face_image serves only
    those bytes)."""
    pid, kind, lines, per_face, layout, crops = m.pid, m.kind, m.lines, m.per_face, m.layout, m.crops
    if crops is not None:
        # the face as the run cut it (its recorded crop on the photo shown); sign positions in photo pixels
        # become crop pixels
        if face in crops:
            x, y, w, h = crops[face]
            f.update(src=f"box:{x},{y},{w},{h}", paths=sign_paths(lines, face, x, y, photo_only=True) or None,
                     approximate=False, w=w, h=h, recorded=True)
    elif kind == "detr":
        return _detr_marks(f, face, m)
    elif kind == "face" and per_face.get(face) and any(
            L.get("sign_xy") for L in lines if L.get("surface", "obverse") == face):
        return _face_model_marks(f, face, m)
    elif kind in ("line", "face") and per_face.get(face) and face in layout["faces"]:
        from cuneiform import lineseg
        im = face_image(pid, face)
        with _LINESEG_LOCK:
            bands, _dface, ang, _ = lineseg.segment(im, n=len(per_face[face]))
        f.update(bands=[[int(a), int(b)] for a, b in bands], labels=per_face[face],
                 deskew_deg=round(float(ang), 2), w=int(im.shape[1]), h=int(im.shape[0]))
    return None


def _size(p: Path) -> tuple[int, int]:
    """(width, height) of the saved crop P: its header's (photo_identity.file_facts, kept per file stat), else decoded
    (a header it cannot read)."""
    got = PI.file_facts(p)
    if isinstance(got.get("width"), int) and isinstance(got.get("height"), int):
        return int(got["width"]), int(got["height"])
    im = _imaging().load(p)
    return int(im.shape[1]), int(im.shape[0])


def _detr_marks(f: dict[str, Any], face: str, m: Marks) -> str | None:
    """FACE's DETR boxes on the crop DETR saw (_detr_files), when the run's prediction records the SHA-256 of both that
    crop and its box file and the files at hand have them (photo_identity.input_proven), and the boxes were made on a
    crop of its size; else none, with the note (DETR_CHANGED, DETR_UNRECORDED; None when no files are recorded).
    Only ebl-detr runs take this route (viewer_core.reader_kind); none writes the record today (the archived ones
    predate it), so none draws boxes until one does: the face reader's detector hashes are provenance of its scale."""
    files = _detr_files(m.run, m.pid, face)
    if files is None:
        return None
    crop_sha, box_sha = (str(PI.file_facts(p)["sha256"]) for p in files)       # kept per file stat
    proofs = (PI.input_proven(m.pred, PI.CROPS, face, crop_sha), PI.input_proven(m.pred, PI.DETECTOR, face, box_sha))
    if False in proofs:
        return DETR_CHANGED
    if None in proofs:
        return DETR_UNRECORDED
    db = detr_boxes(files[1], _detr_thr(m.reader), box_sha)
    if db is not None:
        w, h = _size(files[0])
        if (db["w"], db["h"]) == (w, h):                                    # boxes made on this very crop size
            f.update(src=f"detr:{m.run}", boxes=db["boxes"], approximate=False, w=db["w"], h=db["h"],
                     v=version({"sha256": crop_sha}))
    return None


def _face_model_marks(f: dict[str, Any], face: str, m: Marks) -> str | None:
    """The face model's own emission positions in face-crop pixels: on the crop the run read (its saved crop, verified:
    the set, run_crop, and the file's own bytes against the prediction's record, photo_identity.input_proven) when
    there is one; else on segment_faces + crop(pad 10) of the photo shown (photo-frame positions only, and only on a
    proven photo). A saved crop without that proof is not drawn on: the photo bare, with the note (CROP_CHANGED,
    CROP_UNRECORDED)."""
    cf = run_crop(m.run, m.pid, face)
    crop_sha = str(PI.file_facts(cf)["sha256"]) if cf is not None else None
    proof = PI.input_proven(m.pred, PI.CROPS, face, crop_sha) if crop_sha is not None else None
    why = None
    if cf is not None and crop_sha is not None and proof is None:
        files = _detr_files(m.run, m.pid, face) if m.reader.endswith(":detr") else None
        rc = run_crops(m.run)
        ev = PI.LegacyEvidence(m.pid, face, m.lines, m.placed, rc["cuts"], rc["edges"], rc["new_reads"])
        why = LEGACY_NOTES.get(PI.legacy_crop_proof(m.pred, ev, _size(cf), files[1] if files is not None else None))
    if cf is not None and crop_sha is not None and (proof is True or (proof is None and why is None)):
        w, h = _size(cf)                            # positions in the saved crop's pixels, on that crop
        paths = sign_paths([L for L in m.lines if L.get("xy_frame") == "face"], face, 0, 0)
        f.update(src=f"run:{m.run}", paths=paths or None, approximate=False, w=w, h=h, v=version({"sha256": crop_sha}),
                 proof="hash" if proof is True else "legacy")
        return None
    bx = m.layout["faces"].get(face)
    if bx is not None:                              # photo-pixel positions moved into the crop cut from the photo shown
        im = face_image(m.pid, face)
        paths = sign_paths(m.lines, face, max(0, bx[0] - 10), max(0, bx[1] - 10), photo_only=True) if m.placed else []
        f.update(src="seg", paths=paths or None, approximate=False, w=int(im.shape[1]), h=int(im.shape[0]))
    if cf is None:
        return None
    return CROP_CHANGED if proof is False else why
