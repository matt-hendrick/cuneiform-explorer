"""Tablet issues and kind of text for the Explorer's tablet list (IDEAS I-102), read from the registry
(src/cuneiform/registry/database.py: live over the sources, IDEAS I-217; its tablets, issues and labels tables).

Kind of text uses the rule of 4fd99a9e0e:scripts/metrics/by_kind.py (tested to agree):
  long      most of the tablet's gold is on faces over 24 lines
  multicol  most of it is on multi-column faces (and it is not "long")
  other     the rest
A tablet absent from the registry's tablets table (no gold, or not in an evaluation set) gets kind None.
Genre and object type come from the registry's labels of evalsets.SET_LABELS (python -m cuneiform.set_labels_build,
IDEAS I-116: CDLI catalogue genre, else the eBL genre's top level; catalogue object type, else the gold's @object
line); a tablet in no frozen set gets None for both.

The tables come from the viewer's registry store (dash.STORE, tools/viewer/regstore.py; IDEAS I-333): built in the
background from the viewer's start, so the tablet list never waits for them. Until they are ready annotate() leaves the
rows as they are and its status says "building" (the page shows the list at once and asks again); a registry that
cannot be read (a missing source file, an unreadable cache) is reported, never replaced by empty lists: status() says
why, and annotate() then leaves the rows without "issues" / "text_kind", so the page can say the filters are off
instead of showing a filter that silently matches nothing. The contents are re-read with each new generation of the
store (a changed version(): the benchmark files, the swap lists and the cache).
"""

from __future__ import annotations

from typing import Any
import dash as D
import regstore as RS

from cuneiform import evalsets as E

KINDS = ("long", "multicol", "other")
LABEL_SRC = E.SET_LABELS     # the labels file the registry reads (a new version reaches the page without an edit)
HOW = "uv run python scripts/docs/reg.py status"
NEED = ("tablets", "issues", "labels")

_CACHE: dict[str, Any] = {}  # "info" -> (generation, info)


def text_kind(gold: int, long_face: int, multicol: int) -> str:
    return "long" if long_face * 2 > gold else "multicol" if multicol * 2 > gold else "other"


def _load(reg) -> dict[str, Any]:
    kinds = {pid: text_kind(g or 0, lf or 0, mc or 0) for pid, g, lf, mc in
             reg.rows("SELECT pid, gold_signs, long_face_signs, multicol_signs FROM tablets")}
    issues: dict[str, list[dict[str, Any]]] = {}
    for pid, kind, note, src in reg.rows("SELECT pid, kind, note, source FROM issues ORDER BY pid, kind"):
        issues.setdefault(pid, []).append({"kind": kind, "note": note or "", "source": src or ""})
    lab: dict[str, dict[str, Any]] = {}
    for pid, key, value in reg.rows("SELECT pid, key, value FROM labels WHERE source=? AND key IN "
                                    "('genre', 'ebl_genre', 'object_type', 'atf_object')", [LABEL_SRC]):
        lab.setdefault(pid, {})[key] = value
    return {"kinds": kinds, "issues": issues, "built": reg.built(),
            "genre": {p: d.get("genre") or (d.get("ebl_genre") or "").split(" > ")[0] or "(none)" for p, d in lab.items()},
            "object": {p: d.get("object_type") or ("" if d.get("atf_object") == "none" else d.get("atf_object")) or "(none)"
                       for p, d in lab.items()}}


def _info() -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """(registry contents or None, status for the page)."""
    st = {"path": "the registry (cuneiform.registry)", "available": False, "built": None, "message": ""}
    try:
        reg = D.list_store().need(*NEED)
        hit = _CACHE.get("info")
        if not (hit and hit[0] == reg.generation):
            hit = (reg.generation, _load(reg))
            _CACHE["info"] = hit
    except RS.Building as b:
        st.update(building=b.info, message=f"{b.info['message']}: the issue and kind filters come when it is done")
        return None, st
    except RS.Unavailable as e:
        st["message"] = f"registry not readable ({e}); check it with `{HOW}`. Issue and kind filters are off."
        return None, st
    info = hit[1]
    st.update(available=True, built=info["built"])
    return info, st


def status() -> dict[str, Any]:
    return _info()[1]


def annotate(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Copies of the tablet rows with "issues" (list of {kind, note, source}), "text_kind" (long / multicol /
    other / None = not in the registry), "genre" and "object" (None = not labelled), and the registry status. Without a
    readable registry the rows come back unchanged."""
    info, st = _info()
    if info is None:
        return rows, st
    out = [{**r, "issues": info["issues"].get(r["pid"], []), "text_kind": info["kinds"].get(r["pid"]),
            "genre": info["genre"].get(r["pid"]), "object": info["object"].get(r["pid"])} for r in rows]
    st["n_missing"] = sum(1 for r in out if r["text_kind"] is None)
    return out, st
