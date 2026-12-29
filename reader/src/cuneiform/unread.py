"""What a read did not read, marked instead of left out (IDEAS I-240): a draft edition accounts for what the photo and
the object show, so a scholar can tell "not read" from "nothing there". Markers are never signs: they are `$` lines
of the edition (cuneiform.edition), never lines of a prediction, so no score and no line alignment reads them.

What the read records (face_infer.py, the prediction's KEY, version VERSION):
  rows_empty      {surface: {column: [before, ...]}}: each row the decoder found and left empty (two line breaks with
                  no sign between, a break first or last), by the number of read lines of that surface and column
                  above it. The face targets put a line break between gold lines and drop what is not visible, so a
                  row decoded empty is where the reader saw a line and read nothing on it
  edges_not_read  {edge: why}: an edge strip the photo has beside the obverse (the edge set's, or the live cut's, past
                  the face-view guard) that the period's edge read does not take (cuneiform.edges' table); None when
                  no strip was looked at (a period whose edge read takes no edge cuts none)
What the catalogue says (CDLI, known before any reading; surfaces()): a seal impression per catalogue seal id; an
envelope its object type names that was not read; the other sides of a prism, cone, barrel or cylinder (the layout
rule reads two views of it).

A prediction without KEY was read before face_infer recorded it: its edition says so in its header (none of its rows
or unread edges are marked), never silently."""
from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

VERSION = "v0"
KEY = "unread"
SIDES = ("prism", "cone", "barrel", "cylinder")     # many-sided objects: the layout rule reads two views
PID = re.compile(r"P\d{6}")                            # a CDLI number (objecttypes.PID): the catalogue has it
NOT_RECORDED = "not recorded by this read (it predates the record), so none is marked"
MEASURED = ("obverse", "reverse")     # rows are recorded on these, read in one column and one band: the val study's
NOT_KNOWN = "catalogue"                                # surfaces()'s entry for an id the catalogue does not hold
# The positions at which each period's empty rows are marked: decided on val by cuneiform.unread_markers'
# RULE (the tablet-bootstrap 95% CI of precision minus its control wholly above 0; I-240, mp-face-30's val reads,
# data/derived/i240_markers/study.json). Precision there, with its control: Ur III top .25 (.07); OB top .19 (.09),
# between .11 (.03), bottom .13 (.05); NA top .59 (.28), bottom .33 (.10); NB top .51 (.25), bottom .35 (.09). Not
# marked: Ur III between .16 (.16) and bottom .11 (.02, CI to -.01); MB everywhere; NA and NB between. A period
# not listed (not measured) marks none.
# Measured for this reader only (name, SHA-1 of face.pt + vocab.json), on the val reads of record of 2026-12-08 (their
# sign LM, alpha, beta, blank penalty and saved crops: Ur III's LM was signlm_ur3_4g_v3, not the nc6 LM the recipe
# names since 2026-12-05); a read by any other model marks no row. Only the model is checked: a read at another LM or
# crop route marks rows at precision not measured (I-584 review).
ROWS_MEASURED_FOR = ("mp-face-30", "f41006179f0d433c6f21ae323244d418b2342fda")
ROW_POSITIONS: dict[str, tuple[str, ...]] = {"ur3": ("top",), "ob": ("top", "between", "bottom"), "mb": (),
                                             "na": ("top", "bottom"), "nb": ("top", "bottom")}


def reader_sha1(model_dir: Path) -> str:
    """The reader's identity the row markers are measured for (ROWS_MEASURED_FOR): the SHA-1 of MODEL_DIR's face.pt
    then vocab.json (the weights and the vocabulary the decoded rows index). A missing file stops."""
    return hashlib.sha1((model_dir / "face.pt").read_bytes() + (model_dir / "vocab.json").read_bytes()).hexdigest()


def read_identity(model_dir: Path, *, portable_onnx: bool, recorded: str | None) -> str:
    """Only installed ONNX reads may take the combined weights and vocabulary digest from the release."""
    if not portable_onnx or (model_dir / "face.pt").is_file():
        return reader_sha1(model_dir)
    if recorded is None or not re.fullmatch("[0-9a-f]{40}", recorded):
        from cuneiform.errors import ConfigError
        raise ConfigError(setting="READER_WITH_VOCAB_SHA1",
                          reason="ONNX release lacks a valid weights and vocabulary digest. Install a rebuilt release.")
    return recorded


def record(rows_empty: Mapping[str, Mapping[str, Sequence[int]]], edges_not_read: Mapping[str, str] | None,
           period: str | None, model: tuple[str, str | None], banded: Iterable[str] = ()) -> dict[str, Any]:
    """The prediction's KEY entry: of ROWS_EMPTY only the measured cases (MEASURED; BANDED, face_infer's
    faces_banded "surface:column:k", are not); MODEL the reader's (name, reader_sha1). A reader without both stops
    (rule 4: until I-584 a read without LOGP_CACHE recorded a null SHA-1, so none of its rows was marked)."""
    if model[0] in (None, "") or model[1] in (None, ""):
        raise ValueError(f"unread record: the reader's name and SHA-1 are required, got {model!r}")
    bands = {tuple(b.split(":")[:2]) for b in banded}
    rows = {s: {"0": list(cs["0"])} for s, cs in rows_empty.items()
            if s in MEASURED and set(cs) == {"0"} and cs["0"] and (s, "0") not in bands}
    return {"version": VERSION, "period": period, "model": {"name": model[0], "sha1": model[1]}, "rows_empty": rows,
            "edges_not_read": None if edges_not_read is None else dict(edges_not_read)}


def marked_positions(rec: Mapping[str, Any]) -> tuple[tuple[str, ...], str]:
    """(the positions (top, between, bottom) at which the edition marks the rows of the record REC, the header's
    why): its period's ROW_POSITIONS when its reader is the model they were measured for (ROWS_MEASURED_FOR); else
    none, saying so."""
    model, period = rec.get("model") or {}, rec.get("period")
    if not model.get("sha1"):          # a read before I-584's fix: 759ea1c65a:scripts/recog/unread_restamp.py records its reader
        return (), (f"none: this read did not record its reader's SHA-1 ({model.get('name') or 'reader not named'}; "
                    "a read before I-584), so the reader the markers were measured for cannot be confirmed")
    if model.get("sha1") != ROWS_MEASURED_FOR[1]:
        return (), f"none: row markers not measured for {model.get('name') or 'a reader not recorded'}"
    if period not in ROW_POSITIONS:
        return (), f"none: row markers not measured for {period or 'a read of no known period'}"
    where = ROW_POSITIONS[period]
    return where, (f"those at a face's {' and '.join(where)} (where the period's val study found them a sign of a "
                   "missed line)" if where else "none (no position was a surer sign of a missed line than its "
                   "control on val)")


def recorded(pred: Mapping[str, Any]) -> dict[str, Any] | None:
    """PRED's KEY entry, or None for a read before it was recorded; an entry of another version stops (rule 4)."""
    r = pred.get(KEY)
    if r is None:
        return None
    if r.get("version") != VERSION:
        raise ValueError(f"{pred.get('pid')}: unread record version {r.get('version')!r}, this code reads {VERSION}")
    return r


def runs(before: Iterable[int]) -> list[tuple[int, int]]:
    """Empty rows grouped by place: [(before, how many)] in order (two empty rows between the same read lines are
    one marker of two lines)."""
    out: list[tuple[int, int]] = []
    for b in sorted(before):
        if out and out[-1][0] == b:
            out[-1] = (b, out[-1][1] + 1)
        else:
            out.append((b, 1))
    return out


def not_taken(strips: Iterable[str], edges: Sequence[str]) -> dict[str, str]:
    """{edge: why} of the edge strips STRIPS (photographed, past the face-view guard) the period's edge read, EDGES,
    does not take: face_infer.py's record of them (edges_not_read)."""
    why = f"photographed; this period's reader reads the {', '.join(edges)} edge{'s' * (len(edges) != 1)} only"
    return dict.fromkeys((s for s in strips if s not in edges), why)


def surfaces(pred: Mapping[str, Any], object_type: str | None, seal_ids: Sequence[str] | None) -> dict[str, str]:
    """{surface: why} of what the object has and the read did not read, from the catalogue: OBJECT_TYPE (CDLI's,
    lower case; None for an id with none, e.g. an eBL fragment) and SEAL_IDS (CDLI's seal_id, one per seal; None when
    not known). Surfaces are the edition's: "seal 1", ..., "envelope", and "other sides"."""
    if object_type is None and seal_ids is None:
        return {NOT_KNOWN: "not a CDLI number: the catalogue has no object type or seals for it, so none is marked"}
    out = {}
    read = set(pred.get("faces_read") or [])
    for k, sid in enumerate(seal_ids or [], 1):
        out[f"seal {k}"] = f"a seal impression the CDLI catalogue records ({sid})"
    ot = (object_type or "").lower()
    if "envelope" in ot and ot != "envelope" and not any(s.startswith("envelope") for s in read):
        out["envelope"] = f"the CDLI catalogue's object type is {object_type!r}; no envelope photo was read"
    if ot in SIDES and not pred.get("object_route"):
        out["other sides"] = f"a {ot}: the read took two of its views"
    return out


def seal_list(seal_id: str | None) -> list[str] | None:
    """CDLI's seal_id field as one id per seal ("S003962; S999999" -> two; an id given twice is one seal); None for
    None (not known)."""
    if seal_id is None:
        return None
    return list(dict.fromkeys(s.strip() for s in seal_id.split(";") if s.strip()))


Facts = dict[str, tuple[str | None, list[str] | None]]       # pid -> (object type, seal ids)


def from_catalogue(pids: Iterable[str], snapshot: str | None = None) -> tuple[Facts, str]:
    """({pid: (object type, seal ids)}, where they came from) for the editions of PIDS: with OBJECT_TYPES set (the
    portable read's file, objecttypes.provided_types) its types and no seals (not known); else the CDLI SNAPSHOT
    catalogue's object_type and seal_id (default objecttypes.CATALOGUE_SNAPSHOT). An id that is not a CDLI P-number has neither
    (None, None); a P-number missing from the catalogue stops (objecttypes.object_types)."""
    import os  # noqa: PLC0415

    from . import corpus as C, objecttypes as OT  # noqa: PLC0415  (the catalogue: only for a caller that writes editions)
    pids = list(pids)
    if os.environ.get(OT.TYPES_ENV, "") != "":
        types = OT.object_types(pids)
        return {p: (types[p], None) for p in pids}, f"{OT.types_source()} (seals not known)"
    snap = snapshot or OT.CATALOGUE_SNAPSHOT
    cdli = [p for p in pids if PID.fullmatch(p)]
    types = OT.object_types(pids, C.catalogue(snap) if cdli else {})
    seals = C.seal_ids(snap) if cdli else {}
    return ({p: (types[p], seal_list(seals.get(p)) if p in cdli else None) for p in pids},
            f"the CDLI {snap} catalogue (object_type, seal_id)")

