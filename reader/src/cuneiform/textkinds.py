"""The kinds of text the evaluation failure reviews found hard (IDEAS I-101 (c), FINDINGS §86 item 22): faces over 24
lines, multi-column faces, surfaces other than obverse/reverse (edges, seals and envelopes) and objects other than
tablets. `kinds` counts a text's visible gold signs of each kind. Moved here from 40c19b8c21:scripts/studies/coverage_table.py
(IDEAS I-259) so that the registry's tablets table, the set builders and labellers and the studies import one rule
from the package instead of putting scripts/studies on sys.path; coverage_table.py still prints its table with it."""
from __future__ import annotations

import re
from collections import Counter

from . import atf as A

KINDS = ("face over 24 lines", "multi-column face", "edge, seal or envelope", "object other than a tablet")


def kinds(text: str, pid: str) -> tuple[Counter[str], int]:
    """Visible gold signs per kind (a sign can be of several kinds) and in all."""
    t = A.parse(text, pid)
    obj = re.search(r"^@object\s+(\S.*)$", text, re.M)
    other_obj = bool(obj) and not obj.group(1).strip().startswith("tablet")
    c, tot = Counter[str](), 0
    faces: dict[tuple[str, str], list[A.Line]] = {}
    for ln in t.lines:
        faces.setdefault((ln.surface, ln.column), []).append(ln)
    # multi-column: the obverse or reverse in 2+ columns (cuneiform.atf.face_columns). Before 2026-11-26 any surface
    # with 2+ distinct column values counted: a seal or an edge in columns, or lines before a lone `@column 1` (I-206)
    ncols = A.face_columns(t)
    for (surf, _col), lines in faces.items():
        nv = sum(1 for ln in lines for z in ln.signs if z.visible and z.reading != "x")
        tot += nv
        if sum(ln.span for ln in lines) > 24:
            c["face over 24 lines"] += nv
        if ncols.get(surf, 1) > 1:
            c["multi-column face"] += nv
        if surf.split()[0] not in ("obverse", "reverse"):
            c["edge, seal or envelope"] += nv
        if other_obj:
            c["object other than a tablet"] += nv
    return c, tot
