"""What a face read did, counted from its predictions (IDEAS I-444), for the end of scripts/recog/face_infer.py.

Until 2026-12-03 face_infer printed its per-read summary (edge strips read, envelope tablets, faces scaled by DETR
and the heuristic fallbacks, faces not read) from the counters of its own process. A resumed read (RESUME=1) skips
the tablets an earlier attempt read, so its summary counted only the rest: I-428's resumed reads printed "edges v2:
0 strips read" and "envelope v0: read on 0 tablets" while their predictions hold those lines. Every count here comes
from the predictions themselves (one prediction per tablet, as preds.parquet holds them), so a resumed read and a read
made in one go print the same summary.

What each prediction records (face_infer.py writes it):
  faces_read                       the faces read (with the envelope's): with NSCALE=detr each was scaled by its
                                   detector boxes or fell back (below)
  scale_fallback  (since I-444)    {face: why} of the faces read at the heuristic scale in place of the read's own
                                   (FEW_BOXES, ORACLE_NO_LINES, NO_LINE_COUNT: < 3 detector boxes, an oracle face
                                   with no gold lines, a line model with no count); {} when none. A prediction
                                   written before it has no key: its fallbacks are not known (Counts.unrecorded)
  faces_absent, faces_banded, faces_too_large, edges_read, edges_unread, edges_absent, envelope, object_route
                                   as face_infer.py documents them (object_route: reads made with I-323's
                                   OBJECT_ROUTE, removed by I-599, notebook/REMOVED.md)
Tags name a face as the log always has: <pid>_o / <pid>_r for the obverse and reverse (an envelope face by its own
first letter, as before), <pid>_<surface> for any other surface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from . import envelope as EV
from . import predstore as PS

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

FALLBACK_KEY = "scale_fallback"
# why a face was read at the heuristic scale (the values of a prediction's scale_fallback)
FEW_BOXES = "< 3 detector boxes: the heuristic scale"
ORACLE_NO_LINES = "no gold lines on this face (NSCALE=oracle): the heuristic scale"
NO_LINE_COUNT = "the line model gave no line count: the heuristic scale"
# why an edge strip present was not read (the values of a prediction's edges_unread)
EDGE_NO_SCALE = "the obverse has < 3 DETR boxes: no scale for the strip"
EDGE_TOO_LARGE = "scaled strip > FACE_MAX_CELLS"
_ENV_FACE = {v: k for k, v in EV.SURFACES.items()}     # "envelope obverse" -> "obverse"


def face_tag(pid: str, surface: str) -> str:
    return f"{pid}_{surface[0]}" if surface in ("obverse", "reverse") else f"{pid}_{surface}"


@dataclass
class Counts:
    """The counts of a read's predictions (count())."""
    tablets: int = 0
    faces_read: int = 0                                  # faces read, the envelope's included (NSCALE=detr: scaled)
    fallback: dict[str, list[str]] = field(default_factory=dict)       # why -> faces at the heuristic scale
    unrecorded: list[str] = field(default_factory=list)  # tablets whose prediction does not record its fallbacks
    absent: dict[str, list[str]] = field(default_factory=dict)         # why -> faces with no input
    banded: list[str] = field(default_factory=list)      # <pid>_<f>:<column>:<bands>
    too_large: list[str] = field(default_factory=list)   # <pid>_<f>:<column>, not read (scores 0)
    edges_read: int = 0
    edge_no_scale: list[str] = field(default_factory=list)
    edge_too_large: list[str] = field(default_factory=list)
    edge_guarded: list[str] = field(default_factory=list)  # edges the face-view guard took out (I-366)
    edge_other: dict[str, list[str]] = field(default_factory=dict)  # why -> strips unread for a reason not above
    envelope_tablets: list[str] = field(default_factory=list)
    envelope_absent: dict[str, list[str]] = field(default_factory=dict)  # why -> envelope faces not read
    routes: dict[str, list[str]] = field(default_factory=dict)  # route (or "<route>: unchanged") -> tablets

    def fallbacks(self, why: str) -> list[str]:
        return self.fallback.get(why, [])


def _tagged(pid: str, entry: str) -> str:
    """faces_banded / faces_too_large entry "<surface>:<column>[:<bands>]" -> "<pid>_<s>:<column>[:<bands>]"."""
    surface, _, rest = entry.partition(":")
    return f"{pid}_{surface[0]}:{rest}"


def count(preds: Mapping[str, dict[str, Any]], guard_mark: str) -> Counts:
    """The counts of PREDS ({pid: prediction}, a read's whole set), tablets in predstore order. GUARD_MARK: the start
    of every reason the face-view guard gives (imaging.GUARD_MARK), so this module needs no image code."""
    c = Counts()
    for pid in PS.order(preds):
        p = preds[pid]
        c.tablets += 1
        c.faces_read += len(p.get("faces_read") or [])
        if FALLBACK_KEY in p:
            for surface, why in p[FALLBACK_KEY].items():
                c.fallback.setdefault(why, []).append(face_tag(pid, surface))
        else:
            c.unrecorded.append(pid)
        for surface, why in (p.get("faces_absent") or {}).items():
            c.absent.setdefault(why, []).append(f"{pid}_{surface[0]}")
        c.banded += [_tagged(pid, b) for b in p.get("faces_banded") or []]
        c.too_large += [_tagged(pid, t) for t in p.get("faces_too_large") or []]
        _count_edges(c, pid, p, guard_mark)
        _count_envelope_and_route(c, pid, p)
    return c


def _count_edges(c: Counts, pid: str, p: dict[str, Any], guard_mark: str) -> None:
    c.edges_read += len(p.get("edges_read") or {})
    for surface, why in (p.get("edges_unread") or {}).items():
        if why == EDGE_NO_SCALE:
            c.edge_no_scale.append(f"{pid}_{surface}")
        elif why == EDGE_TOO_LARGE:
            c.edge_too_large.append(f"{pid}_{surface}")
        else:                        # a reason this code does not give (an older read's): named, never dropped
            c.edge_other.setdefault(why, []).append(f"{pid}_{surface}")
    c.edge_guarded += [f"{pid}_{s}" for s, why in (p.get("edges_absent") or {}).items() if guard_mark in why]


def _count_envelope_and_route(c: Counts, pid: str, p: dict[str, Any]) -> None:
    env = p.get("envelope")
    if env is not None:
        if env.get("read"):
            c.envelope_tablets.append(pid)
        for surface, why in (env.get("absent") or {}).items():
            c.envelope_absent.setdefault(why, []).append(f"{pid}_{_ENV_FACE[surface][0]}")
    route = p.get("object_route")
    if route is not None:
        key = route["route"] if route.get("views") else f"{route['route']}: unchanged"
        c.routes.setdefault(key, []).append(pid)
