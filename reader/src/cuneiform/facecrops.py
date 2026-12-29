"""Face-crop sets (data/ext/detr_in/<set>/<pid>_<o|r>.jpg) with a manifest of what was written and what was not.

A crop set is the exact input of the eBL detector and of face_infer.py FACES_DIR=<dir>. Until 2026-11-25 a face
absent from the folder was simply not read: OB val (built from the face-training index, which drops faces with more
than 24 gold lines) silently lost 20 readable faces with >= 3 gold lines (FINDINGS §86). Now every builder writes
<dir>/faces.json, listing for each tablet each of obverse and reverse either as a crop file or as absent with the
reason, and face_infer stops on a tablet or face the manifest does not account for.

  {"builder": "...", "written": "YYYY-MM-DD HH:MM",
   "tablets": {"<pid>": {"obverse": {"file": "<pid>_o.jpg"}, "reverse": {"absent": "<why>"}}}}"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    import numpy as np

    from .imaging import EdgeStrip, Face

MANIFEST = "faces.json"
SURFACES = ("obverse", "reverse")


class FaceSetError(Exception):
    """A crop set does not account for a face face_infer is asked to read: stop, never read fewer faces."""


def crop_name(pid: str, surface: str) -> str:
    return f"{pid}_{surface[0]}.jpg"


def encode_jpeg(crop: np.ndarray, quality: int, what: str | Path = "a crop") -> np.ndarray:
    """The JPEG bytes (a numpy buffer) of CROP at QUALITY: what CropSet.write stores, and what the live route
    LIVE_CROP v1 decodes again, so the two cannot drift apart."""
    import cv2
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise OSError(f"could not encode {what}")
    return buf


# How face_infer.py gets a face when no FACES_DIR is given: cut live from data/img/<pid>.jpg (imaging.segment_faces,
# imaging.crop). A saved crop (CropSet, build_crops.py) is that cut after one JPEG round trip, and the round trip
# alone changes about a quarter of the decoded lines (24% of lines on 20 Ur III val tablets, mean 1.7 grey levels;
# IDEAS I-269, notebook/reports/I-251_smoke_test_2026-11-29.md). LIVE_CROP names the version, recorded in config.json
# "crop_route": v0 = the cut as decoded from the photo (unset reads v0: every live read before 2026-11-29); v1 = the
# cut through the same JPEG encode at q95 as a CropSet (build_crops.py QUALITY=95) and decoded again, which gives
# exactly the pixels of the saved q95 crop (tests/recog/test_crop_route.py). A new version is added, never changed.
LIVE_CROP_ENV = "LIVE_CROP"
LIVE_CROP_VERSIONS = {"v0": None, "v1": 95}         # version -> the JPEG quality of the round trip (None: none)


def live_crop_version(env: Mapping[str, str] | None = None) -> str:
    """LIVE_CROP from ENV (default os.environ): unset is v0; an unknown version stops (ValueError)."""
    from cuneiform.settings import feature_flags as FF
    v = FF.get(LIVE_CROP_ENV, env) or "v0"
    if v not in LIVE_CROP_VERSIONS:
        raise ValueError(f"{LIVE_CROP_ENV}={v!r}: one of {', '.join(LIVE_CROP_VERSIONS)} (facecrops.LIVE_CROP_VERSIONS)")
    return v


def live_face(im: np.ndarray, box: Sequence[int], version: str = "v0") -> np.ndarray:
    """The face at BOX of photo IM as the live route LIVE_CROP=VERSION gives it (imaging.crop, padded 10 px; v1:
    through the q95 JPEG round trip of a saved crop)."""
    import cv2

    from cuneiform import imaging as I
    crop = I.crop(im, box)
    q = LIVE_CROP_VERSIONS[version]
    if q is None:
        return crop
    out = cv2.imdecode(encode_jpeg(crop, q), cv2.IMREAD_COLOR)
    if out is None:
        raise OSError("could not decode the round-tripped crop")
    return out


def live_strip(strip: np.ndarray, version: str = "v0") -> np.ndarray:
    """An edge strip cut at read time (imaging.edge_strips: crop, then the rotation) as the live route LIVE_CROP=VERSION
    gives it (IDEAS I-340): v0 as cut; v1 through the q95 JPEG round trip, as an edge set writes its strips."""
    import cv2
    q = LIVE_CROP_VERSIONS[version]
    if q is None:
        return strip
    out = cv2.imdecode(encode_jpeg(strip, q), cv2.IMREAD_COLOR)
    if out is None:
        raise OSError("could not decode the round-tripped strip")
    return out


def crop_route_of(cfg: dict) -> dict:
    """How a face_infer read got its faces, from its config.json CFG: "crop_route" (recorded since 2026-11-29, IDEAS
    I-269), else inferred from env FACES_DIR (set: saved crops, unset: live v0), with "inferred": True."""
    r = cfg.get("crop_route")
    if r is not None:
        return {**r, "inferred": False}
    fd = (cfg.get("env") or {}).get("FACES_DIR")
    if fd:
        return {"route": "saved", "faces_dir": fd, "jpeg_quality": None, "inferred": True}
    return {"route": "live", "live_crop": "v0", "jpeg_quality": None, "inferred": True}


def crop_route_label(r: dict) -> str:
    """A crop route as one value: saved-q95 | saved (quality not recorded) | live-v0 | live-v1."""
    if r["route"] == "saved":
        return f"saved-q{r['jpeg_quality']}" if r.get("jpeg_quality") else "saved"
    return f"live-{r['live_crop']}"


class CropSet:
    """Writer: crops and the manifest of one crop folder. save() writes faces.json atomically (rename)."""

    def __init__(self, folder: str | Path, builder: str, keep: bool = False, quality: int = 95) -> None:
        self.dir = Path(folder)
        self.quality = quality       # JPEG quality: 95 is cv2.imwrite's default, which the prepare scripts always used
        self.dir.mkdir(parents=True, exist_ok=True)
        self.builder = builder
        self.tablets: dict[str, dict] = {}
        if keep and (self.dir / MANIFEST).exists():      # add to an existing set (a builder run in parts)
            self.tablets = json.loads((self.dir / MANIFEST).read_text(encoding="utf-8"))["tablets"]

    def write(self, pid: str, surface: str, crop: np.ndarray) -> Path:
        f = self.dir / crop_name(pid, surface)
        encode_jpeg(crop, self.quality, f).tofile(str(f))
        self.tablets.setdefault(pid, {})[surface] = {"file": f.name}
        return f

    def copy(self, pid: str, surface: str, src: str | Path) -> Path:
        import shutil
        f = self.dir / crop_name(pid, surface)
        shutil.copyfile(src, f)
        self.tablets.setdefault(pid, {})[surface] = {"file": f.name}
        return f

    def absent(self, pid: str, surface: str, reason: str) -> None:
        if not reason:
            raise ValueError("an absent face needs a reason")
        stale = self.dir / crop_name(pid, surface)
        if stale.exists():                                 # a crop from an earlier build must not be read as this one's
            stale.unlink()
        self.tablets.setdefault(pid, {})[surface] = {"absent": reason}

    def from_segmentation(self, pid: str, im: np.ndarray, faces: Iterable[Face]) -> int:
        """Write the obverse/reverse crops imaging.segment_faces found (`faces`), record the others as absent.
        Returns the number of crops written."""
        from cuneiform import imaging as I
        found = {f.name: f for f in faces}
        n = 0
        for nm in SURFACES:
            if nm in found:
                self.write(pid, nm, I.crop(im, found[nm].box)); n += 1
            elif "whole" in found:
                self.absent(pid, nm, "segment_faces found no separate view (the photo is read as one undivided view)")
            else:
                self.absent(pid, nm, f"segment_faces found no {nm} view in the photo")
        return n

    def save(self) -> Path:
        f = self.dir / MANIFEST
        tmp = f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"builder": self.builder, "written": time.strftime("%Y-%m-%d %H:%M"), "jpeg_quality": self.quality,
                                   "tablets": dict(sorted(self.tablets.items()))}, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, f)
        return f


def load_manifest(folder) -> dict:     # folder unannotated until face_read_inputs' optional crop sets are typed (I-416)
    f = Path(folder) / MANIFEST
    if not f.exists():
        raise FaceSetError(
            f"{f} missing: this crop set does not record which faces were written and which were left out, so a "
            f"missing crop would silently go unread (FINDINGS §86). Rebuild it with its prepare script, or record the "
            f"set as it stands with scripts/data/face_manifest.py (every absent face is then listed with a reason)")
    return json.loads(f.read_text(encoding="utf-8"))


def faces_of(manifest: dict, folder, pid: str) -> tuple[dict[str, Path], dict[str, str]]:
    """({surface: crop path}, {surface: reason absent}) for one tablet; FaceSetError if anything is unaccounted for:
    the tablet or a face not in the manifest, a listed crop missing on disk, or a crop on disk listed as absent."""
    folder = Path(folder)
    entry = manifest["tablets"].get(pid)
    if entry is None:
        raise FaceSetError(f"{folder / MANIFEST}: tablet {pid} is not listed; the crop set was not built for it")
    present, absent = {}, {}
    for nm in SURFACES:
        e = entry.get(nm)
        if e is None:
            raise FaceSetError(f"{folder / MANIFEST}: {pid} {nm} is neither written nor listed as absent")
        f = folder / crop_name(pid, nm)
        png = f.with_suffix(".png")
        if "file" in e:
            g = folder / e["file"]
            if not g.exists():
                raise FaceSetError(f"{g} is listed in {MANIFEST} but missing on disk")
            present[nm] = g
        else:
            if f.exists() or png.exists():
                raise FaceSetError(f"{folder / MANIFEST}: {pid} {nm} is listed as absent ({e['absent']}) but a crop "
                                   f"exists on disk; the manifest and the crops are from different builds")
            absent[nm] = e["absent"]
    return present, absent


# ---------------------------------------------------------------- edge strips (IDEAS I-071)
# An edge-strip set (data/ext/detr_in/<set>/<pid>_edge_<surface>.jpg, already rotated into reading orientation by
# imaging.edge_strips) with <dir>/edges.json, which lists for every tablet each edge surface either as a strip or as
# absent with the reason, and the size of the obverse crop of the face set it was cut beside (the reader scales a strip
# by that obverse's sign-detector boxes, so the two must come from the same segmentation):
#   {"builder": ..., "faces_dir": ..., "tablets": {"<pid>": {"left": {"file": ..., "view": "left", "rot": 90,
#    "box": [x, y, w, h], "obverse_size": [w, h]}, "right": {"absent": "<why>"}, ...}},
#    "photo_sha1": {"<pid>": SHA-1 of the photo the strips were cut from}}
# photo_sha1 (since I-259; a set built before has none): a later photo under the same name (another download, a
# restaged data/img) is then told apart from the one the strips came from.

EDGE_MANIFEST = "edges.json"


def edge_name(pid: str, surface: str) -> str:
    return f"{pid}_edge_{surface}.jpg"


class EdgeSet:
    """Writer of one edge-strip folder; save() writes edges.json atomically."""

    def __init__(self, folder: str | Path, builder: str, faces_dir: str | Path, quality: int = 95) -> None:
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.builder, self.faces_dir, self.quality = builder, Path(faces_dir).as_posix(), quality
        self.tablets: dict[str, dict] = {}
        self.photo_sha1: dict[str, str] = {}

    def add(self, pid: str, strips: Mapping[str, EdgeStrip], absent: dict[str, str],
            obverse_size: Sequence[int] | None, photo_sha1: str | None = None) -> int:
        """Write one tablet's strips ({surface: imaging.EdgeStrip}) and record the absent ones, and the SHA-1 of the
        photo they were cut from when given. Returns strips written."""
        import cv2
        if photo_sha1 is not None:
            self.photo_sha1[pid] = photo_sha1
        ent = self.tablets.setdefault(pid, {})
        for s, st in strips.items():
            f = self.dir / edge_name(pid, s)
            ok, buf = cv2.imencode(".jpg", st.image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if not ok:
                raise OSError(f"could not encode {f}")
            buf.tofile(str(f))
            ent[s] = {"file": f.name, "view": st.view, "rot": st.rot, "box": list(st.box),
                      "obverse_size": list(obverse_size) if obverse_size else None}
        for s, why in absent.items():
            if not why:
                raise ValueError("an absent edge needs a reason")
            ent[s] = {"absent": why}
        return len(strips)

    def save(self) -> Path:
        f = self.dir / EDGE_MANIFEST
        tmp = f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"builder": self.builder, "written": time.strftime("%Y-%m-%d %H:%M"),
                                   "jpeg_quality": self.quality, "faces_dir": self.faces_dir,
                                   "tablets": dict(sorted(self.tablets.items())),
                                   **({"photo_sha1": dict(sorted(self.photo_sha1.items()))} if self.photo_sha1 else {})},
                                  indent=1, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, f)
        return f


def load_edges(folder) -> dict:
    f = Path(folder) / EDGE_MANIFEST
    if not f.exists():
        raise FaceSetError(f"{f} missing: not an edge-strip set (build one with EDGES=1 python -m cuneiform.crop_set_build)")
    return json.loads(f.read_text(encoding="utf-8"))


def edges_of(manifest: dict, folder, pid: str, surfaces: Iterable[str]) -> tuple[dict[str, tuple[Path, dict]], dict[str, str]]:
    """({surface: (strip path, its manifest entry)}, {surface: reason absent}) for the requested edge surfaces of one
    tablet; FaceSetError when the tablet or a surface is not accounted for, or a listed strip is missing on disk."""
    folder = Path(folder)
    entry = manifest["tablets"].get(pid)
    if entry is None:
        raise FaceSetError(f"{folder / EDGE_MANIFEST}: tablet {pid} is not listed; the edge set was not built for it")
    present, absent = {}, {}
    for s in surfaces:
        e = entry.get(s)
        if e is None:
            raise FaceSetError(f"{folder / EDGE_MANIFEST}: {pid} {s} edge is neither written nor listed as absent")
        if "file" in e:
            g = folder / e["file"]
            if not g.exists():
                raise FaceSetError(f"{g} is listed in {EDGE_MANIFEST} but missing on disk")
            present[s] = (g, e)
        else:
            absent[s] = e["absent"]
    return present, absent
