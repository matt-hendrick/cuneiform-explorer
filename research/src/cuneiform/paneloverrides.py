"""Panel override files (I-541, F-0528, the I-472 masked panel review): per-object corrections of which photo view is
which face, with their evidence, for a crop build that names a file explicitly (scripts/studies/i541_crops.py
--overrides).

They carry the corrections of build_face_dataset's SWAP_FILE and DROP_FILE, applied by the same builder code
(build_face_dataset.exchange_views, then the drop list column_rows / face_rows read): swap = a SWAP_FILE id,
drop_face = a DROP_FILE line whose FACE is named after the swap, drop_object = a DROP_FILE `all` line. Unlike those
plain lists, each entry says how sure it is, who found it, who confirmed it and on which views. One file per period
and route, format FORMAT:

    {"format": "panel-overrides/v1", "version": "lb-column-candidate-2026-12-16b", "period": "lb",
     "route": "column", "entries": [ENTRY, ...]}          (optional: "status", "notes", "created_on", "created_by")

ENTRY: {"id", "action" (ACTIONS), "status" (STATUSES), "source" (what found it), "evidence" (a non-empty object: scan
scores, eye sheets, reviews)}, plus "face" for drop_face, "reason" for a drop (its drop-list reason), optional
"notes" and "museum", and for a confirmed entry "confirmed_by", "confirmed_on" (YYYY-MM-DD) and, for swap and
drop_face, "views": the {face: [x, y, w, h]} the decision was made on (the view filter's obverse / reverse before any
swap; a build whose views differ stops). Only confirmed entries are applied; the others are review lists, kept in the
file and never applied. An unknown key, action, status or face, a missing field, a repeated JSON key, a bad date or
conflicting entries stop (rule 4). The caller checks the ids against its own objects."""
from __future__ import annotations

import datetime
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT = "panel-overrides/v1"
ACTIONS = ("swap", "drop_face", "drop_object")
STATUSES = ("confirmed", "undecided", "weak", "unknown", "rejected")    # only "confirmed" is applied
ROUTES = ("column", "single")
FACES = ("obverse", "reverse")
TOP, TOP_OPTIONAL = {"format", "version", "period", "route", "entries"}, {"status", "notes", "created_on", "created_by"}
ENTRY = {"id", "action", "status", "source", "evidence"}
ENTRY_OPTIONAL = {"face", "reason", "views", "confirmed_by", "confirmed_on", "notes", "museum"}

Entry = dict[str, Any]


@dataclass(frozen=True)
class PanelOverrides:
    """A read panel override file: its path, sha256 and version, the period and route it is for, the confirmed
    entries by id (the applied set) and the other entries (review lists, never applied)."""
    path: str
    sha256: str
    version: str
    period: str
    route: str
    applied: dict[str, tuple[Entry, ...]]
    review: tuple[Entry, ...]

    def ids(self) -> set[str]:
        """Every id the file names, applied or for review."""
        return set(self.applied) | {e["id"] for e in self.review}

    def swaps(self, p: str) -> bool:
        return any(e["action"] == "swap" for e in self.applied.get(p, ()))

    def drop_list(self, p: str) -> dict[tuple[str, str], str]:
        """P's confirmed drops as DROP_FILE's {(id, face): reason}."""
        out: dict[tuple[str, str], str] = {}
        for e in self.applied.get(p, ()):
            faces = FACES if e["action"] == "drop_object" else (e["face"],) if e["action"] == "drop_face" else ()
            out.update({(p, nm): e["reason"] for nm in faces})
        return out

    def views(self, p: str) -> dict[str, tuple[int, ...]] | None:
        """The views P's confirmed swap / drop_face was decided on (None for a drop_object alone)."""
        got = [e["views"] for e in self.applied.get(p, ()) if "views" in e]
        return {k: tuple(v) for k, v in got[0].items()} if got else None

    def record(self) -> dict[str, Any]:
        """The provenance a build stores: which file, its version and hash, what it applied and what it held back."""
        return {"format": FORMAT, "path": self.path, "sha256": self.sha256, "version": self.version,
                "period": self.period, "route": self.route,
                "applied": {p: [" ".join(filter(None, (e["action"], e.get("face")))) for e in es]
                            for p, es in sorted(self.applied.items())},
                "review": dict(sorted(Counter(e["status"] for e in self.review).items()))}


def _text(v: object) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _box(b: object) -> bool:
    return isinstance(b, list) and len(b) == 4 and all(type(n) is int for n in b)


def _iso_date(v: Any) -> bool:
    try:
        return datetime.date.fromisoformat(v).isoformat() == v
    except (TypeError, ValueError):
        return False


def _check_fields(e: Entry) -> str | None:
    """The first problem with ENTRY's fields and values, or None."""
    missing, unknown = sorted(ENTRY - e.keys()), sorted(e.keys() - ENTRY - ENTRY_OPTIONAL)
    problems = [
        (bool(missing or unknown), f"missing fields {missing}, unknown fields {unknown}"),
        (not (_text(e.get("id")) and _text(e.get("source"))), "id and source must be non-empty strings"),
        (e.get("action") not in ACTIONS, f"unknown action {e.get('action')!r} (expected one of {ACTIONS})"),
        (e.get("status") not in STATUSES, f"unknown status {e.get('status')!r} (expected one of {STATUSES})"),
        (not (isinstance(e.get("evidence"), dict) and e["evidence"]), "evidence must be a non-empty object"),
    ]
    return next((msg for bad, msg in problems if bad), None)


def _check_action(e: Entry) -> str | None:
    """The first problem with ENTRY's action-specific and confirmation fields, or None."""
    v = e.get("views", {"obverse": [0, 0, 0, 0]})
    confirmed = e["status"] == "confirmed"
    problems = [
        ((e["action"] == "drop_face") != ("face" in e) or e.get("face", "obverse") not in FACES,
         "drop_face needs face obverse or reverse; no other action takes a face"),
        (e["action"] != "swap" and not _text(e.get("reason")), "a drop needs a reason"),
        (not (isinstance(v, dict) and v and not v.keys() - set(FACES) and all(map(_box, v.values()))),
         "views must be {obverse|reverse: [x, y, w, h]} in integers"),
        (confirmed and not _text(e.get("confirmed_by")), "a confirmed entry needs confirmed_by"),
        (confirmed and not _iso_date(e.get("confirmed_on")), "a confirmed entry needs confirmed_on as YYYY-MM-DD"),
        (confirmed and e["action"] != "drop_object" and "views" not in e,
         f"a confirmed {e['action']} needs the views it was decided on"),
    ]
    return next((msg for bad, msg in problems if bad), None)


def check_entry(e: object, where: str) -> Entry:
    """ENTRY checked: a malformed one stops (rule 4)."""
    if not isinstance(e, dict):
        raise ValueError(f"{where}: an entry must be an object")
    problem = _check_fields(e) or _check_action(e)
    if problem is not None:
        raise ValueError(f"{where}: {problem}")
    return e


def _load(path: str | Path, raw: bytes) -> dict[str, Any]:
    """The file's top-level object, checked: not JSON, a repeated key or a malformed top level stops."""
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in pairs]
        if len(set(keys)) != len(keys):           # json keeps the last of a repeated key: a hidden "status" would win
            raise ValueError(f"{path}: a key is repeated in one object: {sorted({k for k in keys if keys.count(k) > 1})}")
        return dict(pairs)
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{path}: not a JSON panel override file ({e})") from None
    problems = [
        (not isinstance(doc, dict) or bool(TOP - doc.keys()) or bool(doc.keys() - TOP - TOP_OPTIONAL),
         f"expected an object with {sorted(TOP)} (optional {sorted(TOP_OPTIONAL)})"),
        (lambda: doc["format"] != FORMAT, f"this reader reads format {FORMAT}"),
        (lambda: not (_text(doc["version"]) and _text(doc["period"])), "version and period must be non-empty strings"),
        (lambda: doc["route"] not in ROUTES, f"route must be one of {ROUTES}"),
        (lambda: not isinstance(doc["entries"], list), "entries must be a list"),
    ]
    for bad, msg in problems:
        if bad() if callable(bad) else bad:
            raise ValueError(f"{path}: {msg}")
    return doc


def _check_conflicts(path: str | Path, applied: dict[str, list[Entry]]) -> None:
    for p, es in applied.items():
        if len(es) > 1 and any(e["action"] == "drop_object" for e in es):
            raise ValueError(f"{path}: {p}: a confirmed drop_object leaves nothing for its other confirmed entries")
        if len({json.dumps(e["views"], sort_keys=True) for e in es if "views" in e}) > 1:
            raise ValueError(f"{path}: {p}: confirmed entries were decided on different views")


def read(path: str | Path) -> PanelOverrides:
    """The panel override file PATH (format above), checked. The same correction listed twice, a confirmed
    drop_object beside another confirmed entry of its id, or confirmed entries of one id decided on other views stop
    too (rule 4)."""
    raw = Path(path).read_bytes()
    doc = _load(path, raw)
    applied: dict[str, list[Entry]] = {}
    review: list[Entry] = []
    seen: set[tuple[str, str, str | None]] = set()
    for k, item in enumerate(doc["entries"], 1):
        e = check_entry(item, f"{path}: entry {k}" + (f" ({item.get('id')})" if isinstance(item, dict) else ""))
        key = (e["id"], e["action"], e.get("face"))
        if key in seen:
            raise ValueError(f"{path}: entry {k} ({e['id']}): {' '.join(filter(None, key[1:]))} is listed twice")
        seen.add(key)
        (applied.setdefault(e["id"], []) if e["status"] == "confirmed" else review).append(e)
    _check_conflicts(path, applied)
    return PanelOverrides(str(path), hashlib.sha256(raw).hexdigest(), doc["version"], doc["period"], doc["route"],
                          {p: tuple(es) for p, es in applied.items()}, tuple(review))
