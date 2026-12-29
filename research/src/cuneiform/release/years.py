"""Which regnal year an Ur III year formula names (IDEAS I-529), so a drafted year fact can be checked by the year it
names rather than by its exact spelling.

  lexicon    every year value (cuneiform.facts) of the Ur III texts of a CDLI snapshot whose catalogue references
             exactly one year (dates_referenced, e.g. "Šulgi.46.03.00"), counted by that year; the evaluated
             tablets (evalsets.eval_pids) are left out
  Namer      a value's year: the majority year of the lexicon's entry when the entry has at least `support` texts
             and its majority share is at least `purity`; a value not in the lexicon takes the year of the unique
             nearest entry within a normalised sign edit distance of `distance` (edit distance / the longer
             value's length); otherwise none
  identity   the share of a read's year facts (lines at the threshold) whose named year is one the tablet's
             catalogue references, with a tablet-bootstrap CI; a fact named no year counts as wrong; a tablet
             whose catalogue references no year is left out (counted)

The settings are chosen on a validation read (tune) and fixed in the release config (rule 3)."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cuneiform import atf as A
from cuneiform import corpus as C
from cuneiform import facts as FX

if TYPE_CHECKING:
    from collections.abc import Iterable

VERSION = "year-identity-v1"
Year = tuple[str, int]
Value = tuple[str, ...]
_REF = re.compile(r"\s*([^.\s]+)\.(\d\d)")
_MU_LINE = re.compile(r"^\s*\d+'?\.\s+mu[\s-]")


def referenced_years(dates: str | None) -> set[Year]:
    """The regnal years (king, year) a catalogue's dates_referenced names; an unknown king (--) or year (00) none."""
    out: set[Year] = set()
    for part in (dates or "").split(","):
        m = _REF.match(part)
        if m and m.group(1) != "--" and m.group(2) != "00":
            out.add((unicodedata.normalize("NFKD", m.group(1)).encode("ascii", "ignore").decode(), int(m.group(2))))
    return out


def year_values(signs: list[str]) -> list[Value]:
    """The year values (cuneiform.facts) of one line's signs."""
    return [tuple(signs[v0:v1]) for kind, _q, (v0, v1) in FX.facts(signs) if kind == "year"]


def lexicon(snapshot: str, exclude: set[str]) -> dict[Value, Counter[Year]]:
    """{year value: {year: texts}} of SNAPSHOT's single-year Ur III texts, those of EXCLUDE left out."""
    cat, tx = C.catalogue(snapshot), C.texts(snapshot)
    lex: dict[Value, Counter[Year]] = {}
    for pid, c in cat.items():
        if c.get("period") != "Ur III" or pid in exclude or pid not in tx:
            continue
        ys = referenced_years(c.get("dates_referenced"))
        mu = [ln for ln in tx[pid].splitlines() if _MU_LINE.match(ln)]
        if len(ys) != 1 or not mu:
            continue
        y = next(iter(ys))
        for L in A.parse("\n".join(["@obverse", *mu]), pid).lines:
            for v in year_values([x.sign for x in L.signs if x.reading != "x"]):
                lex.setdefault(v, Counter())[y] += 1
    return lex


def _edit(a: Value, b: Value) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[:], i
        for j in range(1, len(b) + 1):
            d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (a[i - 1] != b[j - 1]))
    return d[-1]


@dataclass(frozen=True)
class Settings:
    support: int
    purity: float
    distance: float


class Namer:
    """The year a value names, under SETTINGS (module docstring)."""

    def __init__(self, lex: dict[Value, Counter[Year]], s: Settings) -> None:
        self.s = s
        self.labels: dict[Value, Year] = {}
        for v, cnt in lex.items():
            y, k = cnt.most_common(1)[0]
            tot = sum(cnt.values())
            if tot >= s.support and k / tot >= s.purity:
                self.labels[v] = y
        self.memo: dict[Value, Year | None] = {}

    def __call__(self, v: Value) -> Year | None:
        if v in self.labels:
            return self.labels[v]
        if v not in self.memo:
            best, ys = float("inf"), set()
            for e, y in self.labels.items():
                n = max(len(v), len(e))
                if abs(len(v) - len(e)) / n > min(best, self.s.distance) + 1e-9:
                    continue
                d = _edit(v, e) / n
                if d < best - 1e-9:
                    best, ys = d, {y}
                elif abs(d - best) <= 1e-9:
                    ys.add(y)
            self.memo[v] = next(iter(ys)) if best <= self.s.distance + 1e-9 and len(ys) == 1 else None
        return self.memo[v]


def identity_counts(namer: Namer, tablets: Iterable[tuple[str, list[list[str]]]],
                    cat: dict[str, dict[str, str]]) -> tuple[list[int], list[int], int]:
    """Per judged tablet (its catalogue references a year): (year facts naming a referenced year, year facts), and
    the number of year facts on tablets left out. TABLETS: (pid, the sign lines of the read's kept lines)."""
    num: list[int] = []
    den: list[int] = []
    unjudged = 0
    for pid, lines in tablets:
        vals = {v for s in lines for v in year_values(s)}
        ys = referenced_years((cat.get(pid) or {}).get("dates_referenced"))
        if not ys:
            unjudged += len(vals)
            continue
        num.append(sum(namer(v) in ys for v in vals))
        den.append(len(vals))
    return num, den, unjudged
