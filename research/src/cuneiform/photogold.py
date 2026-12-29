"""Does a tablet's photo show the text its gold edits? (IDEAS I-271, FINDINGS §86 item 116.)

The defect (§86 item 115): CDLI's transliteration is the edition of the whole text, while its photo shows one piece of
it, e.g. EA 14 (P271097) and EA 27 (P271181), whose pieces are in several museums: 31% of mb-test2v2's gold, read at
F1 .006 / .008. No reader can find text that is not in the photo, and a model trained on such a pair learns to emit
text it does not see.

Evidence, per face (obverse, reverse), from the photo and the gold, never from a read:
  gold      visible signs and *visible lines* (lines with >= 1 visible sign; per column, the longest column);
  capacity  the lines the photographed face can hold, eBL-DETR's line estimate: crop height / median box height
            (facectc.detr_n, k = 1, boxes with score >= .3; the scale every read of record uses). It does not depend
            on the photo's resolution. A face whose crop holds < 3 boxes has capacity 0 (no detected text);
  cover     min(1, capacity / gold visible lines): the share of the face's gold lines the photo can hold.
Per tablet (obverse + reverse, the faces the detector sees):
  line_cover  the faces' covers weighted by their gold visible signs;
  box_ratio   detector boxes / gold visible signs;
  read_ratio  predicted / gold visible signs of a read, where one exists (a diagnostic: a reading failure lowers it
              too, so it never decides alone);
  pieces      the CDLI museum number names several pieces (evalsets.museum_keys), "(+)" (pieces that do not join
              physically) marked: the prior for the defect, gold-free and photo-free.
A tablet is flagged when its gold holds >= MIN_GOLD visible signs and line_cover < LINE_COVER_MIN or box_ratio <
BOX_RATIO_MIN (the detector rule), or read_ratio < READ_RATIO_MIN (the read rule). The thresholds were fixed on
training data and the three known cases before any evaluation set was swept (cuneiform.fragment_photos
calibrate; the numbers are in §86 item 116). A flag is a candidate, not a verdict: rule 6 opens each flagged photo
against its gold (fragment photo with full gold / wrong object / a long or multi-column face read poorly / other).

builder_warnings() is the check a set builder can make without a detector (warnings only; it drops nothing):
a multi-piece museum number on a text of >= MIN_GOLD visible signs, and gold surfaces with text that the photo shows
no view of; with the face crops' detector boxes it adds the detector rule."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from cuneiform.reader import face_arrays as FA

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from typing import Any

    from . import atf as A
    from .imaging import Face

FACES = ("obverse", "reverse")
MIN_GOLD = 100            # visible gold signs: smaller texts are not swept (too little text to measure a shortfall)
BOX_SCORE = 0.3           # linerecover.MIN_SCORE / detr_n's min_score
MIN_BOXES = 3             # detr_n's own minimum
# Fixed 2026-11-29 on the training tablets with cached detector output (cuneiform.fragment_photos calibrate:
# faces_mb4's 35 and faces_ob1sbu_d's 99 tablets of >= 100 visible signs) and on the three known cases, before any
# evaluation set was swept (data/derived/fragment_photos_v0/calibration.json). Training: line_cover q01 .47, q02 .58,
# q05 .67, median .95 (3 of 134 under .5); box_ratio q01 .060, q02 .065, q05 .097, median .50 (1 of 134 under .05).
# Known: EA 14 .099 / .0098, EA 27 .157 / .0129, EA 155 .280 / .110 (line_cover / box_ratio): all three under .5.
LINE_COVER_MIN = 0.5      # the photo can hold under half of the gold's lines
BOX_RATIO_MIN = 0.05      # under 5 detector boxes per 100 visible gold signs
READ_RATIO_MIN = 0.15     # a read emits under 15% of the gold's visible signs (I-271's brief)
MIN_VIEW_SIGNS = 20       # builder_warnings: a gold surface with this much text and no view in the photo


@dataclass
class FaceGold:
    signs: int = 0                                   # visible gold signs
    lines: int = 0                                   # visible lines of the longest column
    columns: dict[str, int] = field(default_factory=dict)  # column -> visible lines


def visible_signs(line: A.Line) -> int:
    """Visible gold signs of an atf.Line as the scorer keeps them (no omitted, no x)."""
    return sum(1 for s in line.signs if s.visible and s.status != "omitted" and s.reading != "x")


def gold_faces(text: A.Text) -> dict[str, FaceGold]:
    """{surface head: FaceGold} of an atf.Text (every surface; a lone `@surface` / `@face` counts as the obverse,
    as lineloss.face_of)."""
    heads = {(ln.surface or "obverse").split()[0] for ln in text.lines}
    single = not ({"obverse", "reverse"} & heads)
    out: dict[str, FaceGold] = {}
    for ln in text.lines:
        h = (ln.surface or "obverse").split()[0]
        if single and h in ("surface", "face"):
            h = "obverse"
        n = visible_signs(ln)
        fg = out.setdefault(h, FaceGold())
        fg.signs += n
        if n:
            fg.columns[ln.column] = fg.columns.get(ln.column, 0) + 1
    for fg in out.values():
        fg.lines = max(fg.columns.values(), default=0)
    return out


def index_faces(rows: list[dict[str, Any]]) -> dict[str, FaceGold]:
    """{face: FaceGold} of one tablet's rows of a training face index (data/faces_*/index.jsonl: "signs" with "<nl>"
    between lines; a band of a long face adds its lines to its face; a column row (COLUMNS=1, "column") is a column)."""
    out: dict[str, FaceGold] = {}
    for r in rows:
        lines, cur = [], 0
        for t in r["signs"] + ["<nl>"]:
            if t == "<nl>":
                lines.append(cur); cur = 0
            else:
                cur += 1
        fg = out.setdefault(r["face"], FaceGold())
        col = str(r.get("column") or "0")
        fg.signs += sum(lines)
        fg.columns[col] = fg.columns.get(col, 0) + sum(1 for n in lines if n)
    for fg in out.values():
        fg.lines = max(fg.columns.values(), default=0)
    return out


def face_capacity(boxes: Sequence[Sequence[float]], crop_h: int) -> tuple[int, int]:
    """(boxes with score >= BOX_SCORE, the line capacity facectc.detr_n gives, 0 under MIN_BOXES boxes)."""
    n = sum(1 for b in boxes if b[5] >= BOX_SCORE)
    cap = FA.detr_n(boxes, crop_h, 1.0, BOX_SCORE) if n >= MIN_BOXES else None
    return n, cap or 0


def face_cover(gold_lines: int, capacity: int) -> float | None:
    """The share of a face's gold lines its photo can hold (None: no gold line on it)."""
    if gold_lines <= 0:
        return None
    return min(1.0, capacity / gold_lines)


def tablet_evidence(gold: dict[str, FaceGold], det: dict[str, tuple[int, int] | None] | None,
                    pred_signs: int | None = None, pieces: int = 1) -> dict[str, Any]:
    """The evidence and flags of one tablet. gold: gold_faces / index_faces; det: {face: (boxes, capacity)} from
    face_capacity, or None for a face with no detector output (it is left out of line_cover and box_ratio: a face the
    photo shows no view of is builder_warnings' views check, not a detector measure); det None, or no face with gold
    measured: the detector rule is not applied. pred_signs: a read's predicted signs (None: no read)."""
    total = sum(fg.signs for fg in gold.values())
    o_r = {f: gold[f] for f in FACES if f in gold and gold[f].signs}
    g_or = sum(fg.signs for fg in o_r.values())
    ev: dict[str, Any] = {"gold_signs": total, "gold_or_signs": g_or,
                "gold_lines": "/".join(f"{f[0]}{fg.lines}" for f, fg in o_r.items()), "pieces": pieces,
                "line_cover": None, "box_ratio": None, "read_ratio": None, "flags": []}
    seen = {f: (fg, d) for f, fg in o_r.items() if det is not None and (d := det.get(f)) is not None}
    if seen:
        cov, boxes, caps, g_seen = 0.0, 0, [], 0
        for f, (fg, (nb, cap)) in seen.items():
            boxes += nb
            g_seen += fg.signs
            caps.append(f"{f[0]}{cap}")
            cov += fg.signs * (face_cover(fg.lines, cap) or 0.0)
        ev["line_cover"] = round(cov / g_seen, 3)
        ev["box_ratio"] = round(boxes / g_seen, 4)
        ev["capacity"] = "/".join(caps)
        ev["boxes"] = boxes
        ev["faces_measured"] = "/".join(f[0] for f in seen)
    if pred_signs is not None and total:
        ev["read_ratio"] = round(pred_signs / total, 3)
    if total >= MIN_GOLD:
        if ev["line_cover"] is not None and ev["line_cover"] < LINE_COVER_MIN:
            ev["flags"].append("lines")
        if ev["box_ratio"] is not None and ev["box_ratio"] < BOX_RATIO_MIN:
            ev["flags"].append("boxes")
        if ev["read_ratio"] is not None and ev["read_ratio"] < READ_RATIO_MIN:
            ev["flags"].append("read")
    return ev


def museum_pieces(museum_no: str) -> tuple[int, bool]:
    """(pieces a CDLI museum number names, whether any is joined indirectly, "(+)")."""
    from .evalsets import museum_keys
    return max(1, len(museum_keys(museum_no or ""))), "(+)" in (museum_no or "")


_SAID_NO_CATALOGUE: set[str] = set()   # each reason the catalogue could not be read, said once


def catalogue_museum_no(pid: str) -> str | None:
    """The CDLI 2022 catalogue's museum number of a P-number (None for any other id, or a P-number it lacks). Without
    the catalogue (a bare clone) the museum-number check is skipped, said once per reason on stdout: it only ever
    warns. The catalogue is corpus's own cached copy (corpus.catalogue, the one seam), asked at each call: no second
    reference keeps it alive after corpus drops it (IDEAS I-410: a test process kept ~0.4 GB through this one), and
    a missing catalogue is not remembered either (asking again is a stat of the snapshot folder): a latch here made
    every later call skip in that process, even once corpus.catalogue could answer (CI run 35: a test that ran
    mb_prepare without a catalogue made test_photogold's stand-in catalogue unread)."""
    if not pid.startswith("P"):
        return None
    from . import corpus as C
    try:
        cat = C.catalogue()
    except FileNotFoundError as e:
        if str(e) not in _SAID_NO_CATALOGUE:
            print(f"photo-gold check: no CDLI catalogue ({e}); the museum-number check is skipped")
            _SAID_NO_CATALOGUE.add(str(e))
        return None
    return cat.get(pid, {}).get("museum_no")


def warn_tablet(pid: str, atf_text: str, faces: Iterable[Face], museum_no: str | None = None,
                out: Callable[[str], object] = print) -> list[str]:
    """builder_warnings for an evaluation-set builder: the tablet's gold (atf.parse of ATF_TEXT), the views
    segment_faces found (FACES: imaging.Face) and its museum number; each warning printed as `photo-gold warning: ...`.
    Nothing is dropped or changed."""
    from . import atf as A
    ws = builder_warnings(pid, gold_faces(A.parse(atf_text, pid)), views={f.name for f in faces}, museum_no=museum_no)
    for w in ws:
        out(f"photo-gold warning: {w}")
    return ws


def museum_warnings(ids: Iterable[str], texts: dict[str, str]) -> list[str]:
    """builder_warnings' museum-number check over a training build's ids (TEXTS: id -> C-ATF): only ids whose
    catalogue museum number names several pieces are parsed. A text that does not parse is skipped here: the build
    records it as a drop (build_face_dataset.work)."""
    from . import atf as A
    out: list[str] = []
    for i in ids:
        m = catalogue_museum_no(i)
        if m in (None, "") or museum_pieces(m)[0] < 2 or i not in texts:
            continue
        try:
            g = gold_faces(A.parse(texts[i], i))
        except Exception:                            # noqa: BLE001 - recorded by the build as a parse-error drop
            continue
        out += builder_warnings(i, g, museum_no=m)
    return out


def builder_warnings(pid: str, gold: dict[str, FaceGold], views: set[str] | None = None, museum_no: str | None = None,
                     det: dict[str, tuple[int, int] | None] | None = None) -> list[str]:
    """Warnings for a set builder (prints nothing, drops nothing): the photo may not show the gold's text. views: the
    view names segment_faces found (None: not checked); museum_no: the CDLI museum number (None: not checked); det:
    the face crops' detector evidence as tablet_evidence takes it (None: no detector run yet)."""
    out = []
    total = sum(fg.signs for fg in gold.values())
    if museum_no is not None and total >= MIN_GOLD:
        n, indirect = museum_pieces(museum_no)
        if n > 1:
            out.append(f"{pid}: museum number names {n} pieces{' (indirect join)' if indirect else ''} "
                       f"({museum_no.strip()}) and the gold has {total} visible signs: check the photo shows them all")
    if views is not None:
        missing = [f"{f} ({fg.signs})" for f, fg in gold.items() if fg.signs >= MIN_VIEW_SIGNS and f in FACES
                   and f not in views]
        if missing:
            out.append(f"{pid}: gold text on {', '.join(missing)} but the photo shows no such view")
    if det is not None:
        ev = tablet_evidence(gold, det)
        if {"lines", "boxes"} & set(ev["flags"]):
            out.append(f"{pid}: the photo holds too little text for its gold (line cover {ev['line_cover']}, "
                       f"boxes/gold {ev['box_ratio']}, gold {ev['gold_or_signs']} signs on {ev['gold_lines']} lines, "
                       f"capacity {ev.get('capacity')}): a fragment photo with the full gold?")
    return out
