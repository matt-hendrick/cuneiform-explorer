"""Review advisories on a saved draft, per surface (I-712): cues for a reader to check a surface against its photo.
They never change, remove or add a reading, and they never say a surface is blank.

Two kinds, each with a status per surface read:

  repeat        one sign makes up the whole native reading of an obverse or reverse (at least 2 tokens, every column,
                before numerals are parsed or lines filtered): flagged, else clear. Repetition can be genuine.
  missing_text  the sign detector kept MISSING_TEXT_BOXES or more boxes (score >= SCORE_THRESHOLD) on an obverse or
                reverse that was read, and the draft holds no sign there ("x" not counted): flagged, else clear. The
                threshold was chosen on the six E24 validation reads, gold presence only: 11 of 13 flagged faces had
                gold text, against 70 of 191 unflagged faces with no sign (the I-712 missing-text study,
                notebook/reports/I-712_missing_text.md, landing with the I-712 study branch). The cue never claims
                writing: "No signs read here. Check the photo."

A status is "unchecked" when the evidence is not there: no detector report for the face (NO_DETECTOR_REPORT), or a
surface the rule does not cover (NOT_COVERED: edges, envelopes and other sides). Unchecked never means passed. A build
that requires the evidence (release config detector_evidence "required") stops on a face without its report instead,
naming the object and surface (rule 4)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.errors import MissingInputError, StaleArtifactError

if TYPE_CHECKING:
    from collections.abc import Iterable

REPEAT, MISSING_TEXT = "repeat", "missing_text"
FACES = ("obverse", "reverse")
MISSING_TEXT_BOXES = 10
SCORE_THRESHOLD = 0.3            # the detector score the boxes were kept at when MISSING_TEXT_BOXES was chosen
NO_DETECTOR_REPORT, NOT_COVERED = "no_detector_report", "surface_not_covered"


def native_tokens(lines: Iterable[dict[str, Any]], surface: str) -> list[str]:
    """SURFACE's tokens as the reader wrote them, across all its columns."""
    return [t for line in lines if line["surface"] == surface for t in (line.get("atf") or "").split()]


def repeat_flagged(tokens: list[str]) -> bool:
    return len(tokens) >= 2 and len(set(tokens)) == 1


def surfaces(pred: dict[str, Any]) -> list[str]:
    """The surfaces PRED read or holds lines on: obverse and reverse first, then the others sorted."""
    named = ({str(s) for s in pred.get("faces_read") or []} | {str(s) for s in pred.get("edges_read") or {}}
             | {str(line["surface"]) for line in pred.get("lines") or []})
    return [s for s in FACES if s in named] + sorted(named - set(FACES))


def face_boxes(detr_dir: Path, pid: str, surface: str) -> int | None:
    """The boxes the detector kept on PID's SURFACE (DETR_DIR/<pid>_<o|r>.json), None when there is no such file. A
    file kept at another score than SCORE_THRESHOLD stops: MISSING_TEXT_BOXES means something else there."""
    f = Path(detr_dir) / f"{pid}_{surface[0]}.json"
    if not f.is_file():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    if d.get("score_thr") != SCORE_THRESHOLD:
        raise StaleArtifactError(subject=f"{pid} {surface}", path=str(f), ids=(pid,),
                                 reason=f"detector boxes kept at score {d.get('score_thr')}, but the missing-text "
                                        f"threshold was chosen at {SCORE_THRESHOLD}")
    return len(d.get("boxes") or [])


def _row(surface: str, kind: str, status: str, **evidence: float | str | None) -> dict[str, Any]:
    return {"surface": surface, "kind": kind, "status": status, "evidence": evidence}


def surface_advisories(pid: str, pred: dict[str, Any], detr_dir: Path | None, *,
                       required: bool = False) -> list[dict[str, Any]]:
    """PID's advisories, one per surface and kind ({surface, kind, status, evidence}), from its saved prediction PRED
    and the detector's box files in DETR_DIR (None: no detector report). REQUIRED: a face read without its box file
    stops, naming PID and the face, where it would otherwise be unchecked."""
    lines = pred.get("lines") or []
    read = set(pred.get("faces_read") or [])
    out = []
    for s in surfaces(pred):
        tokens = native_tokens(lines, s)
        signs = sum(1 for t in tokens if t.lower() != "x")
        if s in FACES:
            top = Counter(tokens).most_common(1)[0][1] / len(tokens) if tokens else None
            out.append(_row(s, REPEAT, "flagged" if repeat_flagged(tokens) else "clear", tokens=len(tokens),
                            top_share=top))
        else:
            out.append(_row(s, REPEAT, "unchecked", unchecked=NOT_COVERED))
        if s not in FACES or s not in read:
            out.append(_row(s, MISSING_TEXT, "unchecked", unchecked=NOT_COVERED))
            continue
        boxes = None if detr_dir is None else face_boxes(detr_dir, pid, s)
        if boxes is None:
            if required:
                raise MissingInputError(subject=f"{pid} {s}", ids=(pid,),
                                        path=None if detr_dir is None else str(detr_dir),
                                        reason=f"{pid} {s} was read, but there is no detector report for it, and this "
                                               "build requires one for its missing-text advisory")
            out.append(_row(s, MISSING_TEXT, "unchecked", unchecked=NO_DETECTOR_REPORT))
            continue
        out.append(_row(s, MISSING_TEXT, "flagged" if boxes >= MISSING_TEXT_BOXES and signs == 0 else "clear",
                        boxes=boxes, signs=signs, min_boxes=MISSING_TEXT_BOXES, score_threshold=SCORE_THRESHOLD))
    return out


def summary(tablets: Iterable[tuple[str, list[dict[str, Any]]]], kind: str) -> str | None:
    """The read log's line for KIND: the flagged surfaces of TABLETS ((pid, its advisories)), the first ten named."""
    named = [f"{pid} {a['surface']}" for pid, rows in tablets for a in rows
             if a["kind"] == kind and a["status"] == "flagged"]
    if not named:
        return None
    shown = ", ".join(named[:10]) + (f" and {len(named) - 10} more" if len(named) > 10 else "")
    if kind == REPEAT:
        return f"Check {shown} against the photo. Only one sign repeats across the face. Repetition can be genuine."
    return f"No signs read here: {shown}. Check the photo."          # never a claim of writing (coordinator 18:34)
