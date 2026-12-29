"""Sign 3-grams of a text for the near-copy checks (IDEAS I-055, FINDINGS §69): the whole sign sequence with the
line break as a token (`<nl>`), visible signs only (x and invisible signs dropped); texts with fewer than MIN_GRAMS
distinct 3-grams are too short to tell a duplicate from a shared formula. Moved from
scripts/studies/near_dup_audit.py (IDEAS I-527), which the set builders and studies used to import by path."""
from collections.abc import Iterable
from typing import Any

from cuneiform import atf as A

MIN_GRAMS = 5


def grams_from_lines(lines: Iterable[list[str]]) -> frozenset[tuple[str, ...]]:
    seq = [s for ln in lines if ln for s in ln + ["<nl>"]]
    return frozenset(zip(seq, seq[1:], seq[2:]))


def grams_from_atf(text: str, pid: str) -> frozenset[tuple[str, ...]]:
    t = A.parse(text, pid)
    return grams_from_lines([[z.sign for z in ln.signs if z.visible and z.reading != "x"] for ln in t.lines])


def grams_from_seq(seq: Iterable[str]) -> list[Any]:
    lines, cur = [], []
    for s in seq:
        if s == "<nl>":
            lines.append(cur); cur = []
        else:
            cur.append(s)
    return lines + [cur]
