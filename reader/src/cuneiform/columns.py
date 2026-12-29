"""Column layout of a tablet face (multi-column tablets, IDEAS I-022, FINDINGS §59).

width_columns(boxes, width) splits a face into k equal-width columns, k = face width / (5 x median sign-box width),
from eBL DETR boxes [x, y, w, h, label, score] in face-crop pixels. Ur III multi-column faces have no blank
strip between columns (a gap rule on box coverage found almost none on val) and rarely a visible ruling, but
a column is ~5 sign widths wide. Reading order: obverse columns left to right, reverse columns right to left
(the tablet is turned over its bottom edge), so callers reverse the list for the reverse.
gold_columns(atf) gives the number of columns per surface of an ATF transliteration, for evaluation.
proportional_columns, gold_column_lengths and valley_columns place the boundaries of the oracle arms COLUMNS=oracle-prop
and oracle-gap (IDEAS I-023: upper bounds that know the gold column count, never a reading rule).
The gold-free OB column finder (COLUMNS=finder, IDEAS I-349 / I-390) failed its gate (F-0152) and was removed (I-493;
notebook/REMOVED.md): 72348dae1c:src/cuneiform/columns.py has it."""
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from cuneiform import atf as A

Box = Sequence[Any]                  # a detector box [x, y, w, h, label, score]


def width_columns(boxes: Iterable[Box], width: int, per_col: float = 5.0, min_score: float = 0.3) -> list[tuple[int, int]]:
    """Equal-width columns, k = round(width / (per_col x median sign-box width)) (>= 1; whole face when < 3 boxes).
    Ur III multi-column faces have no blank strip between columns (a ruling at most), but a column holds ~5
    sign widths, so the face width in sign widths gives the count (per_col chosen on Ur III val, FINDINGS §59)."""
    bx = [b for b in boxes if b[5] >= min_score]
    if len(bx) < 3:
        return [(0, width)]
    k = max(1, round(width / (per_col * float(np.median([b[2] for b in bx])))))
    return [(width * i // k, width * (i + 1) // k) for i in range(k)]


def gold_columns(atf: str) -> dict[str, int]:
    """{face: number of columns} for the tablet's obverse/reverse (cuneiform.atf.face_columns: 1 when no `@column` is
    given; columns with no readable line count). Text before any surface line is the obverse: before 2026-11-26 this
    returned {} for an OB text with no `@obverse` line, so `COLUMNS=oracle` read its 2-4 columns as one (IDEAS I-206);
    it also counted an envelope's or a `@face`'s columns as the tablet obverse's."""
    return A.face_columns(A.parse(atf))


def split_at(width: int, cuts: Iterable[float]) -> list[tuple[int, int]]:
    """[(x0, x1)] of the columns between the sorted interior cut positions CUTS of a face WIDTH px wide."""
    xs = [0] + [round(c) for c in sorted(cuts)] + [width]
    return [(xs[i], xs[i + 1]) for i in range(len(xs) - 1)]


def proportional_columns(shares: Sequence[float], width: int) -> list[tuple[int, int]]:
    """Columns of widths in proportion to SHARES (left to right in the image), filling WIDTH px."""
    tot = float(sum(shares))
    if len(shares) < 2:
        return [(0, width)]
    acc, cuts = 0.0, []
    for s in shares[:-1]:
        acc += s
        cuts.append(width * acc / tot)
    return split_at(width, cuts)


def gold_column_lengths(t: A.Text, face: str, k: int) -> list[float]:
    """The line length of each of FACE's K gold columns, in gold order (column 1 first): the 90th percentile of the
    tokens (signs and gaps) per text line; a column with no text line takes the median of the others (1 if none).
    Lines before the face's first `@column` line (column "0") are its column 1, as in atf.face_columns."""
    per: dict[int, list[int]] = {}
    for ln in t.lines:
        if ln.surface != face:
            continue
        c = 1 if ln.column in ("0", "") else int(ln.column) if str(ln.column).isdigit() else None
        if c is None or not 1 <= c <= k:
            continue
        per.setdefault(c, []).append(max(1, len(ln.tokens)))
    vals = {c: float(np.percentile(v, 90)) for c, v in per.items()}
    fill = float(np.median(list(vals.values()))) if vals else 1.0
    return [vals.get(c, fill) for c in range(1, k + 1)]


def valley_columns(boxes: Iterable[Box], width: int, k: int, min_score: float = 0.3) -> tuple[list[tuple[int, int]], bool]:
    """K columns cut at the K-1 lowest points of the detector boxes' horizontal coverage (the number of boxes over
    each x, smoothed over one median box width), each cut at least width / (2K) from the face's sides and from the
    other cuts. Returns (columns, placed): with < 3 boxes there is no coverage to place a cut, so the columns are
    equal widths and placed is False (the caller counts and reports them)."""
    bx = [b for b in boxes if b[5] >= min_score]
    if k < 2:
        return [(0, width)], True
    if len(bx) < 3:
        return [(width * i // k, width * (i + 1) // k) for i in range(k)], False
    cov = np.zeros(width + 1)
    for b in bx:
        x0, x1 = max(0, int(b[0])), min(width, int(b[0] + b[2]))
        cov[x0:x1 + 1] += 1
    win = max(1, round(float(np.median([b[2] for b in bx]))))
    sm = np.convolve(cov, np.ones(win) / win, mode="same")
    sep = width / (2.0 * k)
    cuts: list[float] = []
    for x in np.argsort(sm, kind="stable"):
        if x < sep or x > width - sep or any(abs(x - c) < sep for c in cuts):
            continue
        cuts.append(float(x))
        if len(cuts) == k - 1:
            break
    if len(cuts) < k - 1:                       # cannot happen with sep = width / 2k, but never a silent short count
        raise ValueError(f"valley_columns: placed {len(cuts)} of {k - 1} cuts on a {width} px face")
    return split_at(width, cuts), True

