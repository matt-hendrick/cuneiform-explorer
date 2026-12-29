"""Where a read drops gold signs inside the lines it read, by position in the line, and why at the line end (IDEAS
I-531; FINDINGS §80 measured it for the older models).

Per gold line the scorer paired with a predicted line (score.align_lines), the scored gold signs (not omitted, not x)
are aligned to the predicted signs exactly as the scorer aligns them (score.align_ops). Each visible gold sign is then
matched (M), substituted (S) or deleted (D: no predicted sign stands for it). A deletion is past the trace when no
predicted sign stands after it in the edit script (the reader emitted nothing further on the line), and before the
trace when none stands before it. score.align_ops resolves ties so that an ambiguous deletion goes as early in
the line as it can (the line-end rate is the conservative one); line_signs(reverse=True) aligns the reversed lines,
putting it as late as it can go, so the two bound where the alignment alone may place a deletion. Its position is its place among the line's visible signs: the first K, the last K
or the middle, for lines of at least 2K + 1 visible signs, so every such line has all three (position()).

Damage (damage_flags): a visible gold sign that is itself damaged (#), or that stands next to a gap ([...]), an x or a
restored sign in the line's token list.

The class of a deletion past the trace (tail_cause), tried in the order of CAUSES, each from a measured fact (the
order decides overlaps; the caller reports each fact's count on its own too):
  w_wrapped       the line's deleted tail is read on the predicted lines around it (the caller names them), among
                  the signs their own pairings leave unmatched (wrapped): one gold line written over several rows (a
                  year name), a row the reader split, or a trace that changed rows, so the scorer's one-to-one line
                  pairing cannot credit it
  d_damage        the gold sign is damaged or next to a break (damage_flags)
  c_decode        a read of the same faces with the same model and no LM (greedy CTC) emitted a sign at that gold
                  position: the model's posteriors held it and the beam with the LM dropped it (only where such a
                  read exists; None elsewhere, never assumed)
  b_before_ink    the sign detector found a sign box on the line's row past the reader's last emission
                  (tail_geometry): the reader's trace stopped before ink in the crop
  a_boundary      no box past the last emission, which sits within ROOM_EDGE median emission spacings of the face
                  crop's right boundary: the trace reaches the crop boundary. A geometric class, not a cause: complete
                  lines reach the boundary as often (I-531's review)
  e_room          room is left on the row and the detector sees no sign there either
  u_unmeasured    no geometry for the line (no sign positions, a gold face with columns, no detector file)"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from . import atf as A
from . import score as S

if TYPE_CHECKING:
    from collections.abc import Sequence

POSITIONS = ("first", "middle", "last")
CAUSES = ("w_wrapped", "d_damage", "c_decode", "b_before_ink", "a_boundary", "e_room", "u_unmeasured")
ROOM_EDGE = 1.0        # median emission spacings: a last emission this near the crop's right boundary reaches it (§80)
BEYOND = 0.5           # a detector box counts as past the trace when its centre is this many spacings right of it
ROW = 0.5              # ... and its centre within this many line pitches of the last emission's height
BOOT_N, BOOT_SEED = 2000, 0


@dataclass(frozen=True)
class GoldSign:
    """One visible gold sign of a paired line: its place among the line's visible signs (index of n), its place
    among the scored signs (k, the scorer's sign index: score.Score.gold_flags), the sign, its alignment op (M, S,
    D), whether a deletion is before or past the predicted trace, and the damage flag."""
    index: int
    n: int
    k: int
    sign: str
    op: str
    before_trace: bool
    past_trace: bool
    damage: bool


def position(index: int, n: int, k: int) -> str | None:
    """'first', 'middle' or 'last' for the INDEX-th of N visible signs, the first and last K at each end; None for a
    line shorter than 2K + 1 (it has no middle to compare with)."""
    if k < 1 or n < 2 * k + 1:
        return None
    if index < k:
        return "first"
    if index >= n - k:
        return "last"
    return "middle"


def scored_signs(line: A.Line) -> list[A.Sign]:
    """The gold signs the scorer aligns: not omitted, not x (score.score)."""
    return [x for x in line.signs if x.status != "omitted" and x.reading != "x"]


def damage_flags(line: A.Line) -> list[bool]:
    """Per scored sign of LINE (scored_signs' order): damaged itself, or next to a gap, an x or a restored sign in
    the line's tokens."""
    toks = line.tokens

    def broken(t: object) -> bool:
        return isinstance(t, A.Gap) or (isinstance(t, A.Sign) and (t.reading == "x" or t.status in ("restored",
                                                                                                    "unread")))
    out = []
    for i, t in enumerate(toks):
        if not isinstance(t, A.Sign) or t.status == "omitted" or t.reading == "x":
            continue
        near = [toks[j] for j in (i - 1, i + 1) if 0 <= j < len(toks)]
        out.append(t.status == "damaged" or any(broken(u) for u in near))
    return out


def line_signs(gold: A.Line, pred: A.Line | None, reverse: bool = False) -> list[GoldSign]:
    """The visible gold signs of GOLD aligned to PRED (None: the line was not read; every sign deleted, before and
    past the empty trace). REVERSE: align the reversed lines (an ambiguous deletion as late as it can go), the
    result in the line's own order."""
    g = scored_signs(gold)
    vis = [x.visible for x in g]
    dmg = damage_flags(gold)
    p = [x.sign for x in pred.signs if x.reading != "x"] if pred is not None else []
    align = reversed_ops if reverse else S.align_ops
    ops = align([x.sign for x in g], vis, p) if g else []
    op_of: dict[int, tuple[str, bool, bool]] = {}
    for t, (op, gi, _pj) in enumerate(ops):
        if gi is None:
            continue
        before = not any(o[2] is not None for o in ops[:t])
        past = not any(o[2] is not None for o in ops[t + 1:])
        op_of[gi] = (op, before and op == "D", past and op == "D")
    n = sum(vis)
    out: list[GoldSign] = []
    idx = 0
    for k, x in enumerate(g):
        if not x.visible:
            continue
        op, before, past = op_of[k]
        out.append(GoldSign(idx, n, k, x.sign, op, before, past, dmg[k]))
        idx += 1
    return out


def reversed_ops(gold: list[str], visible: list[bool], pred: list[str]) -> list[tuple[str, int | None, int | None]]:
    """score.align_ops of the reversed sequences, turned back into the forward order and indices."""
    ng, npred = len(gold), len(pred)
    ops = S.align_ops(gold[::-1], visible[::-1], pred[::-1])
    return [(op, None if gi is None else ng - 1 - gi, None if pj is None else npred - 1 - pj) for op, gi, pj in
            reversed(ops)]


def spacing(lines_xy: Sequence[Sequence[Sequence[float]]]) -> float | None:
    """The median distance between consecutive emissions of a face's (or tablet's) lines; None under 10 spacings
    (§80's rule: too few to measure by)."""
    sp = [float(np.hypot(b[0] - a[0], b[1] - a[1])) for v in lines_xy if v for a, b in pairwise(v)]
    return float(np.median(sp)) if len(sp) >= 10 else None


def pitch(line_heights: Sequence[float]) -> float | None:
    """The median gap between consecutive line heights of a face (lines in reading order); None under two lines."""
    gaps = [abs(b - a) for a, b in pairwise(line_heights) if abs(b - a) > 0]
    return float(np.median(gaps)) if gaps else None


def tail_geometry(last_xy: Sequence[float], crop_width: float, spacing_px: float, pitch_px: float,
                  box_centres: Sequence[Sequence[float]]) -> tuple[float, int]:
    """(room, boxes past) for a line whose last emission is at LAST_XY: the room to the crop's right boundary in
    spacings, and the detector boxes (centres) on the line's row (within ROW pitches of its height) whose centre is
    more than BEYOND spacings right of it."""
    x, y = float(last_xy[0]), float(last_xy[1])
    room = (crop_width - x) / spacing_px
    past = sum(1 for cx, cy in box_centres if cx > x + BEYOND * spacing_px and abs(cy - y) <= ROW * pitch_px)
    return room, past


def found_signs(tail: Sequence[str], residual: Sequence[str]) -> list[bool]:
    """Per sign of TAIL, whether the scorer's sign alignment of TAIL to RESIDUAL (in order) matches it."""
    if not tail or not residual:
        return [False] * len(tail)
    hit = {gi for op, gi, _ in S.align_ops(list(tail), [True] * len(tail), list(residual)) if op == "M"}
    return [i in hit for i in range(len(tail))]


def wrapped(tail: Sequence[str], residual: Sequence[str]) -> bool:
    """Whether the deleted tail signs TAIL are found, at least half of them, in RESIDUAL (the unmatched signs of the
    neighbouring predicted lines, in reading order), in order (found_signs)."""
    return bool(tail) and sum(found_signs(tail, residual)) >= max(1, -(-len(tail) // 2))


def tail_cause(wrap: bool, damage: bool, decode_emitted: bool | None, geometry: tuple[float, int] | None) -> str:
    """The cause of one deletion past the trace (CAUSES, in their order): WRAP the line's tail is read on the next
    predicted line (wrapped); DAMAGE the gold sign's damage flag; DECODE_EMITTED whether a no-LM read emitted a sign
    there (None: no such read); GEOMETRY tail_geometry's (room, boxes past), None where it cannot be measured."""
    room, past = geometry if geometry is not None else (None, None)
    tests = (("w_wrapped", wrap), ("d_damage", damage), ("c_decode", decode_emitted is True),
             ("u_unmeasured", geometry is None), ("b_before_ink", past is not None and past > 0),
             ("a_boundary", room is not None and room < ROOM_EDGE))
    return next((c for c, ok in tests if ok), "e_room")


def contrast(terms: Sequence[tuple[np.ndarray, np.ndarray, float]], n: int = BOOT_N,
             seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """sum over TERMS (num, den, weight) of weight * sum(num) / sum(den), pooled over tablets, with a paired
    tablet-bootstrap 95% interval: every array holds one entry per tablet, and a resample draws the same tablets for
    all of them (N resamples, SEED). A resample in which a denominator sums to 0 has no value and is left out."""
    arrs = [(np.asarray(a, dtype=float), np.asarray(b, dtype=float), float(w)) for a, b, w in terms]
    sizes = {len(x) for a, b, _ in arrs for x in (a, b)}
    if len(sizes) != 1 or not sizes.pop():
        raise ValueError("contrast: one entry per tablet in every array, at least one tablet")
    if any(b.sum() == 0 for _, b, _ in arrs):
        raise ValueError("contrast: a ratio with no denominator")
    point = sum(w * a.sum() / b.sum() for a, b, w in arrs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arrs[0][0]), size=(n, len(arrs[0][0])))
    dens = [b[idx].sum(1) for _, b, _ in arrs]
    ok = np.all([d > 0 for d in dens], axis=0)
    vals = sum(w * a[idx].sum(1)[ok] / d[ok] for (a, _, w), d in zip(arrs, dens, strict=True))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def ratio_ci(num: np.ndarray, den: np.ndarray) -> tuple[float, float, float]:
    """A pooled ratio with its tablet-bootstrap 95% interval."""
    return contrast([(num, den, 1.0)])
