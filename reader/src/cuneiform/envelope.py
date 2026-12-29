"""Envelope photos as extra surfaces (IDEAS I-329; ENVELOPE=v0, adopted by F-0139, unconditional since I-338).

Many Old Babylonian and Ur III tablets were sealed in a clay envelope that repeats or summarises the text. The gold
writes it after `@envelope` (or `@case`), and the scorer's parse names those surfaces "envelope obverse", "envelope
reverse", "envelope seal 1" and so on. CDLI photographs the envelope apart from the tablet: /dl/photo/<P>_e.jpg (the
2026 asset records mark it with artifact_aspect "envelope"). No reader read that photo before this, so every envelope
sign in a val gold counted as missed.

ENVELOPE=v0 (face_infer.py; always on, stamped in config.json "pipeline"; only a declared legacy override turns it off):
  * which tablets: candidates(): an envelope asset record in CDLI's 2026 catalogue (records(): the tracked list
    benchmark/records/cdli_envelope_assets_2026.json, built from the raw pages by write_assets), or a HEAD that
    answered with a photo. F-0139 found the records and the HEADs in agreement on every val tablet and on 130 of 130
    and 0 of 159 in a backlog sample, so a tablet with neither is read without one and needs no request;
  * the envelope photo set (PHOTOS under the data root, scripts/data/envelope_photos.py head / fetch): one HEAD of
    /dl/photo/<P>_e.jpg per tablet (heads.jsonl), the photos CDLI serves (photos/<P>_e.jpg, manifest.jsonl);
  * an envelope crop set (ENVELOPE_DIR, scripts/data/envelope_photos.py crops; facecrops.CropSet's format, its builder
    names ENVELOPE=v0): every tablet of the run, each of obverse and reverse either a crop of the envelope photo or
    absent with its reason (no envelope photo: the HEAD's outcome; no such view). A tablet never checked is not in
    the set, and the read stops (rule 4);
  * faces cut by the val rule without gold: viewfilter.faces (VIEW_FILTER=v0's artefact and view rules) with no
    object type, since the photo is of the envelope (the tablet-and-envelope clause, which keeps the smaller object,
    must not fire on it); the two largest views are named obverse and reverse, the upper one obverse;
  * each face read with the run's model, LM and decode, and with NSCALE=detr scaled by the eBL detector boxes of
    those crops (ENVELOPE_DETR_DIR, <pid>_<o|r>.json; required, as DETR_DIR is for the tablet's faces);
  * lines named SURFACES ("envelope obverse", "envelope reverse"), after the tablet's lines, column 0, no sign_xy.
How the scorer pairs them (score.score): predicted and gold lines are put in surface order (score.ordered: obverse,
bottom, reverse, top, left, right, then every other surface in its written order) and paired by Needleman-Wunsch on
their signs; surface names are not compared otherwise. The gold's envelope surfaces sort after the tablet's, and so do
these lines. A read under a legacy override has no envelope lines, and its envelope gold counts as missed (recall)."""
from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform.paths.data_root import data_dir

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from typing import Any

    import numpy as np

    from .viewfilter import Choice

ENV = "ENVELOPE"                 # the retired flag's name: crop builders still write "ENVELOPE=v0" into faces.json
DIR_ENV = "ENVELOPE_DIR"
DETR_ENV = "ENVELOPE_DETR_DIR"
VERSIONS = ("v0",)
RULE = {"v0": "the CDLI envelope photo (/dl/photo/<P>_e.jpg) read as two more surfaces: VIEW_FILTER=v0 faces with no "
              "object type (two largest views, upper = obverse), the run's model, LM and decode, scaled by the "
              "detector boxes of those crops; lines 'envelope obverse' / 'envelope reverse' after the tablet's"}
SURFACES = {"obverse": "envelope obverse", "reverse": "envelope reverse"}
URL = "https://cdli.earth/dl/photo/{p}_e.jpg"
PHOTO_SET = Path("ext") / "cdli_envelope"        # under the data root: heads.jsonl, photos/, manifest.jsonl, SOURCE.json


class EnvelopeError(Exception):
    """An envelope setting or input that cannot be read as intended: stop, never read fewer surfaces."""


def version(env: Mapping[str, str] | None = None) -> str | None:
    """The envelope read this process runs: VERSIONS[-1] always (unconditional since IDEAS I-338), None only under a
    declared legacy override (cuneiform.settings.feature_flags.LEGACY; PIPELINE_LEGACY in ENV, default os.environ)."""
    from cuneiform.settings import feature_flags as FF
    return None if FF.behaviour("envelope", env) == FF.OFF else FF.BEHAVIOURS["envelope"].version


def photo_set(root: Path | None = None) -> Path:
    """The envelope photo set's folder (the data root's, or ROOT/PHOTO_SET for a test)."""
    return (data_dir() if root is None else Path(root)) / PHOTO_SET


def builder_names(builder: str | None, v: str) -> bool:
    """Whether a crop set's builder string says it was built for ENVELOPE=V."""
    return f"{ENV}={v}" in (builder or "")


def heads(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """{pid: the last HEAD record} of the envelope photo set (heads.jsonl): status 200 with an image type is a photo,
    404 none; anything else was never written (an error is retried, never read as 'no photo')."""
    f = photo_set(root) / "heads.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if not f.exists():
        return out
    for ln in f.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["pid"]] = r
    return out


def photos(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """{pid: manifest record} of the envelope photos held (manifest.jsonl; each names its file under photos/)."""
    f = photo_set(root) / "manifest.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if not f.exists():
        return out
    for ln in f.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["pid"]] = r
    return out


def outcome(h: dict[str, Any]) -> str:
    """One HEAD record as a word: photo (200, an image), none (404)."""
    if h["status"] == 200 and str(h.get("type", "")).startswith("image/"):
        return "photo"
    if h["status"] == 404:
        return "none"
    raise EnvelopeError(f"{h['pid']}: HEAD record {h} is neither a photo nor a 404 (never written as an outcome)")


RECORDS = Path("bulk_2026") / "pages" / "artifact-assets"   # under the data root: CDLI's 2026 asset records (raw pages)
ASSETS = "cdli_envelope_assets_2026.json"   # benchmark/records/: the envelope asset records, as a small tracked list
INPUT_IN, INPUT_OUT = "data/ext/detr_in/{name}_env", "data/ext/detr_out/{name}_env"   # a set's envelope inputs


def pages_records(root: str | Path | None = None) -> dict[str, tuple[str, ...]]:
    """{pid: (asset type: aspect, ...)} of every CDLI 2026 asset record whose artifact_aspect names an envelope, from
    the raw pages of data/bulk_2026 (artifact_assets.csv has no aspect column). Missing pages stop (EnvelopeError).
    The source of the tracked list ASSETS (write_assets); a read uses that list (records)."""
    d = (data_dir() if root is None else Path(root)) / RECORDS
    files = sorted(d.glob("*.json.gz"))
    if not files:
        raise EnvelopeError(f"{d}: no raw artifact-assets pages (python -m cuneiform.cdli_snapshot_build): the envelope list "
                            f"benchmark/records/{ASSETS} is built from CDLI's 2026 asset records")
    out: dict[str, list[str]] = {}
    for f in files:
        for r in json.loads(gzip.decompress(f.read_bytes())):
            a = r.get("artifact_aspect") or ""
            if "envelope" in a:
                out.setdefault(f"P{int(r['artifact_id']):06d}", []).append(f"{r['asset_type']}: {a}")
    return {p: tuple(v) for p, v in sorted(out.items())}


def write_assets(out: Path, root: str | Path | None = None) -> dict[str, object]:
    """Write the tracked list (ASSETS, IDEAS I-335): every tablet with an envelope asset record in CDLI's 2026 raw
    pages, with its asset types and aspects. Public catalogue metadata, about 1,300 tablets, so a read needs neither
    the raw pages (2,463 files) nor a network request to know which tablets may have an envelope photo; a portable
    read (cuneiform read) runs the envelope read from it. Returns what it wrote."""
    rec = pages_records(root)
    doc = {"about": "CDLI 2026 asset records whose artifact_aspect names an envelope (cuneiform.envelope.records reads "
                    "this list; scripts/data/envelope_photos.py assets rebuilds it from the raw pages)",
           "source": f"data/{RECORDS.as_posix()} (CDLI 2026 snapshot, scripts/data/cdli_snapshot.py)",
           "tablets": len(rec), "records": {p: list(v) for p, v in rec.items()}}
    head = json.dumps({k: v for k, v in doc.items() if k != "records"}, indent=1, ensure_ascii=False)[:-2]
    rows = ",\n".join(f"  {json.dumps(p)}: {json.dumps(v, ensure_ascii=False)}" for p, v in doc["records"].items())
    Path(out).write_text(f'{head},\n "records": {{\n{rows}\n }}\n}}\n', encoding="utf-8",
                         newline="\n")   # one tablet a line
    return doc


@lru_cache(maxsize=4)
def records(file: str | None = None) -> dict[str, tuple[str, ...]]:
    """{pid: (asset type: aspect, ...)} of every tablet with a CDLI 2026 envelope asset record: the tracked list
    benchmark/records/ASSETS (FILE for a test), built from the raw pages by write_assets. A missing list stops."""
    from cuneiform.paths import repo_files as BF
    f = Path(file) if file not in (None, "") else BF.benchmark_path(ASSETS, must_exist=False)
    if not f.is_file():
        raise EnvelopeError(f"{f} missing: the envelope asset records (scripts/data/envelope_photos.py assets)")
    return {p: tuple(v) for p, v in json.loads(f.read_text(encoding="utf-8"))["records"].items()}


def candidates(pids: Iterable[str], root: Path | None = None, assets: Path | None = None) -> list[str]:
    """The tablets of PIDS that may have an envelope photo: an envelope asset record (CDLI 2026, the tracked list;
    ASSETS a test's list), or a HEAD that answered with a photo (the photo set under ROOT, default the data root's).
    F-0139: the records and the HEADs agree on every val tablet, and on 130 of 130 and 0 of 159 in a backlog sample,
    so a tablet with neither is read without one and needs no request."""
    rec = records(None if assets is None else str(assets))
    hd = heads(root)
    return [p for p in pids if p in rec or (p in hd and outcome(hd[p]) == "photo")]


def status(pids: Iterable[str], root: Path | None = None, assets: Path | None = None) -> dict[str, str]:
    """{pid: "photo" | why it has none} for PIDS. A candidate whose photo was never HEAD-checked stops
    (EnvelopeError: run scripts/data/envelope_photos.py head --run SRC_RUN), never read as 'no photo' (rule 4)."""
    rec = records(None if assets is None else str(assets))
    hd = heads(root)
    out, unchecked = dict[str, str](), list[str]()
    for p in pids:
        if p in hd:
            out[p] = "photo" if outcome(hd[p]) == "photo" else f"CDLI serves no envelope photo (HEAD 404, {hd[p]['checked']})"
        elif p in rec:
            unchecked.append(p)
        else:
            out[p] = "no envelope asset record (CDLI 2026 catalogue)"
    if unchecked:
        raise EnvelopeError(f"{len(unchecked)} tablets have an envelope asset record but their photo was never "
                            f"HEAD-checked ({', '.join(unchecked[:8])}): run scripts/data/envelope_photos.py head --run "
                            "<SRC_RUN> (and fetch, crops) first")
    return out


def input_dirs(name: str) -> tuple[str, str]:
    """(ENVELOPE_DIR, ENVELOPE_DETR_DIR) a job builds for a set named NAME (crops, then the detector over them)."""
    return INPUT_IN.format(name=name), INPUT_OUT.format(name=name)


def faces(im: np.ndarray) -> Choice:
    """The envelope photo's faces by the val rule without gold: viewfilter.faces with no object type (module doc)."""
    from . import viewfilter as VF
    return VF.faces(im, None)
