"""The object type of each tablet, known before any reading: the CDLI catalogue's object_type (snapshot
CATALOGUE_SNAPSHOT), or a file of types given instead (TYPES_ENV, provided_types: the portable read's, IDEAS I-335).

The view filter (cuneiform.viewfilter) reads it to tell an envelope from its tablet, the crop and face builders record
where it came from (types_source), and the edition marks the surfaces of an object a read does not take
(cuneiform.unread). An id that is not a CDLI P-number (an eBL fragment) has no object type; a P-number missing from
the catalogue stops (rule 4).

(Reading objects that are not flat tablets by their type, OBJECT_ROUTE, IDEAS I-323, was rejected twice, F-0134 and
F-0260, and removed: notebook/REMOVED.md.)"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any
    from collections.abc import Iterable, Mapping

TYPES_ENV = "OBJECT_TYPES"   # a file of object types given instead of the catalogue (provided_types; IDEAS I-335)
CATALOGUE_SNAPSHOT = "2026"
PID = re.compile(r"^P\d{6}$")


class ObjectTypeError(RuntimeError):
    """An object type cannot be known: a P-number missing from the catalogue, or an unreadable types file (rule 4)."""


def provided_types(path: str | Path) -> dict[str, dict[str, Any]]:
    """The object types a read was given instead of the catalogue (TYPES_ENV; IDEAS I-335): a JSON file
    {"source": where they came from, "types": {pid: object type}}, as catalogue rows {pid: {"object_type": type}}.
    The portable read writes one with the photos it fetches (CDLI's API: /artifacts/<n>.json artifact_type, the field
    the 2026 snapshot's object_type was taken from, python -m cuneiform.cdli_snapshot_build). A file without both keys stops."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ObjectTypeError(f"{TYPES_ENV}={path}: not a readable JSON file ({e})") from e
    if not isinstance(d, dict) or not d.get("source") or not isinstance(d.get("types"), dict):
        raise ObjectTypeError(f"{TYPES_ENV}={path}: needs \"source\" and \"types\" ({{pid: object type}})")
    return {p: {"object_type": t} for p, t in d["types"].items()}


def types_source(env: Mapping[str, str] | None = None) -> str:
    """Where this process takes the object types from: the CDLI catalogue snapshot, or the file TYPES_ENV names with
    its source (recorded in a crop set's builder and a read's config.json)."""
    f = (os.environ if env is None else env).get(TYPES_ENV)
    if not f:
        return f"CDLI {CATALOGUE_SNAPSHOT} snapshot, object_type"
    src = json.loads(Path(f).read_text(encoding="utf-8")).get("source")
    return f"{TYPES_ENV}={Path(f).as_posix()} ({src})"


def object_types(pids: Iterable[str], catalogue: dict[str, dict[str, Any]] | None = None) -> dict[str, str | None]:
    """pid -> the catalogue's object_type, lower case ('' when the row has none); None for an id that is not a CDLI
    P-number (eBL fragments have no object_type). A P-number with no catalogue row stops (rule 4).
    catalogue: pid -> fields (default corpus.catalogue(CATALOGUE_SNAPSHOT), under the data root; with TYPES_ENV set,
    the types of that file instead, provided_types: a read of tablets fetched with their types, IDEAS I-335).
    The default catalogue is opened only when PIDS hold a P-number: ids that are not CDLI P-numbers (eBL fragments)
    have no CDLI type to look up, so they do not need the snapshot (a bare clone has none). A TYPES_ENV file, a
    declared input, is always read and checked."""
    pids = list(pids)
    where = f"the {CATALOGUE_SNAPSHOT} catalogue"
    if catalogue is None and os.environ.get(TYPES_ENV):
        catalogue, where = provided_types(os.environ[TYPES_ENV]), f"{TYPES_ENV}={os.environ[TYPES_ENV]}"
    elif catalogue is None and not any(PID.match(p) for p in pids):
        catalogue = {}                             # nothing to look up: every id maps to None below
    elif catalogue is None:
        from . import corpus as C, rootswitch as RS
        RS.use_data_root()
        catalogue = C.catalogue(CATALOGUE_SNAPSHOT)
    out, missing = dict[str, str | None](), list[str]()
    for p in pids:
        if not PID.match(p):
            out[p] = None
        elif p not in catalogue:
            missing.append(p)
        else:
            out[p] = (catalogue[p].get("object_type") or "").strip().lower()
    if missing:
        raise ObjectTypeError(f"{len(missing)} CDLI tablets have no row in {where}, so their object type is unknown: "
                              f"{missing[:10]}")
    return out
