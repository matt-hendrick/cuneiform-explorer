"""Sign 3-grams for copy screens, with and without the line break (IDEAS I-597, rule 8 from I-595).

A text is a list of lines; a line a list of its signs in order, with None where a sign is lost, restored or unread
(a caller that knows only the visible signs passes them without None). The screens of record count 3-grams in four
ways, and this module is the one place each is written:

  nl_grams      the line break a token ("<nl>"), lost signs dropped: v1-v4's near-copy lists and the near-verbatim
                test of every guard (below)
  joined_grams  every sign joined across breaks and gaps: a pool text's running text
  line_grams    inside each line, lost signs dropped: v5's within-line coverage
  run_grams     inside each run (consecutive signs of one line, none lost): the line-break-free measure

The near-verbatim test of every training input (near_verbatim, Screen; cuneiform.leakguard composes the lists it
measured; notebook/findings/records/2026-12-13_guard-consolidation.md) counts grams (nl_grams with every sign in one
numeral spelling, tokenoptions.numeral_names, so a gold read under one parse and a text built under another compare
like with like): Jaccard >= CONTAIN, or the text holds >= CONTAIN of a gold of >= MIN_COVER 3-grams; a gold under
MIN_GRAMS is not tested.

A short fragment broken at both ends of every line makes 3-grams across each break (and each gap) that no other
manuscript holds, since its lines break elsewhere: with nl_grams NA val P397406 reaches .495 of a parallel that
carries its whole passage. The line-break-free measure (lf_coverage, is_copy: I-597's study and the NB test2 pairs
report) counts the evaluation text's run_grams against the other text's joined_grams, so neither text's breaks cost a
3-gram; its bar is the near-copy lists' (.8 of >= 20 3-grams).
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

Gram = tuple[str, ...]
NL = "<nl>"
LF_COV, LF_MIN = 0.8, 20       # the near-copy lists' bar (coverage .8 of >= 20 3-grams), the break taken out
# The near-verbatim test (FINDINGS §69, the near-copy lists' hop 1, the reading pairs' screen, the held-out guards)
CONTAIN, MIN_COVER, MIN_GRAMS = 0.8, 20, 5
Grams = frozenset[tuple[str, ...]]


def _grams(seq: list[str]) -> set[Gram]:
    return set(zip(seq, seq[1:], seq[2:]))


def nl_grams(lines: Iterable[Sequence[str | None]]) -> frozenset[Gram]:
    """3-grams over the whole text with the line break a token, lost signs dropped (v1-v4, NearCopyScreen)."""
    seq: list[str] = []
    for ln in lines:
        s = [x for x in ln if x is not None]
        if s:
            seq += [*s, NL]
    return frozenset(_grams(seq))


def joined_grams(lines: Iterable[Sequence[str | None]]) -> frozenset[Gram]:
    """3-grams of the running text: every visible sign joined across breaks and gaps."""
    return frozenset(_grams([x for ln in lines for x in ln if x is not None]))


def line_grams(lines: Iterable[Sequence[str | None]]) -> frozenset[Gram]:
    """3-grams inside each line, lost signs dropped (v5's within-line 3-grams)."""
    out: set[Gram] = set()
    for ln in lines:
        out |= _grams([x for x in ln if x is not None])
    return frozenset(out)


def run_grams(lines: Iterable[Sequence[str | None]]) -> frozenset[Gram]:
    """3-grams inside each run of consecutive signs of one line, a lost sign (None) ending the run."""
    out: set[Gram] = set()
    for ln in lines:
        cur: list[str] = []
        for x in [*ln, None]:
            if x is None:
                out |= _grams(cur)
                cur = []
            else:
                cur.append(x)
    return frozenset(out)


def atf_lines(src: str, pid: str = "") -> list[list[str | None]]:
    """The lines of an ATF text with a sign: each sign's name, None where it is not visible or an unread x."""
    from . import atf as A
    out = []
    for L in A.parse(src, pid).lines:
        s = [x.sign if x.visible and x.reading != "x" else None for x in L.signs]
        if any(x is not None for x in s):
            out.append(s)
    return out


def lf_hits(golds: dict[str, frozenset[Gram]], text: frozenset[Gram]) -> list[tuple[str, int, int]]:
    """(gold, k, n) of every gold of GOLDS ({id: run_grams}) that TEXT (joined_grams) copies by is_copy; brute force
    over the golds, for a screen of a few hundred."""
    return [(p, k, len(g)) for p, g in golds.items() if is_copy(k := len(g & text), len(g))]


def lf_coverage(gold: Iterable[Sequence[str | None]], text: Iterable[Sequence[str | None]]) -> tuple[int, int]:
    """(k, n): how many of GOLD's n run 3-grams TEXT's running text holds."""
    a = run_grams(gold)
    return len(a & joined_grams(text)), len(a)


def is_copy(k: int, n: int) -> bool:
    """The line-break-free near-copy test: >= LF_COV of >= LF_MIN run 3-grams held."""
    return n >= LF_MIN and k >= LF_COV * n - 1e-9


def gold_readings(ds: dict[str, dict[str, Any]], parse: str | None) -> list[dict[str, Grams]]:
    """The sealed golds' grams ({tablet: grams}) of the frozen set files DS (sealedsets.docs): their gold ATF read
    under each set's frozen gold parse, and, when PARSE is given and differs from a set's, under PARSE as well
    (sealedsets.text_hits: pairs tokenized under v5 split numerals the v4 golds keep whole, IDEAS I-567/I-596). A set
    file with no gold signs holds nothing to compare; one with gold signs and no gold ATF or gold parse stops
    (KeyError: rule 4)."""
    ds = {code: d for code, d in ds.items() if d["gold_signs"]}
    out = [{p: grams(ls) for code, d in ds.items() for p, ls in _gold_lines(code, d["gold_parse"], d).items()}]
    if parse is not None:
        again = {p: grams(ls) for code, d in ds.items() if d["gold_parse"] != parse
                 for p, ls in _gold_lines(code, parse, d).items()}
        if again:
            out.append(again)
    return [r for r in out if r]


_LINES: dict[tuple[str, str, str], dict[str, list[list[str | None]]]] = {}


def _gold_lines(code: str, parse: str, d: dict[str, Any]) -> dict[str, list[list[str | None]]]:
    """Set CODE's gold ATF (its frozen file D) under gold parse PARSE, as lines of sign names (None: not visible or an
    unread x, as sealedguard.gold_signs leaves them out); cached per gold content and parse."""
    key = (code, hashlib.sha1(json.dumps(d["gold"], sort_keys=True).encode("utf-8")).hexdigest(), parse)
    if key not in _LINES:
        from . import atf as A
        opts = A.gold_parse_options(parse)
        _LINES[key] = {p: [[x.sign if x.visible and x.reading != "x" else None for x in L.signs]
                           for L in A.parse(atf, **opts).lines] for p, atf in d["gold"].items()}
    return _LINES[key]


def grams(lines: Iterable[Sequence[str | None]]) -> Grams:
    """The near-verbatim test's 3-grams: nl_grams with each sign in tokenoptions.numeral_names' spelling (I-541's review,
    point 5: a v4 gold's 35(DISZ) or 7,30 against a text's split 3(U) 5(DISZ), 7(DISZ) 3(U)); both sides of every
    comparison go through here."""
    from . import tokenoptions as TO
    return nl_grams([[y for x in ln for y in ((None,) if x is None else TO.numeral_names(x))] for ln in lines])


def text_grams(atf: str, pid: str = "") -> Grams:
    """grams of an ATF text: its visible signs, an unread x left out."""
    return grams(atf_lines(atf, pid))


def row_grams(signs: Sequence[str]) -> Grams:
    """grams of a face target or pair row: its signs with NL between lines."""
    lines: list[list[str]] = [[]]
    for x in signs:
        if x == NL:
            lines.append([])
        else:
            lines[-1].append(x)
    return grams(lines)


def near_verbatim(gold: Grams, text: Grams) -> bool:
    """Whether TEXT carries GOLD (both grams): Jaccard >= CONTAIN, or >= CONTAIN of a gold of >= MIN_COVER 3-grams
    held (a shorter gold is covered by shared formulae: only a near-identical text counts); a gold under MIN_GRAMS
    3-grams is too short to test."""
    if len(gold) < MIN_GRAMS:
        return False
    k = len(gold & text)
    return k >= CONTAIN * (len(gold) + len(text) - k) - 1e-9 or (len(gold) >= MIN_COVER
                                                                  and k >= CONTAIN * len(gold) - 1e-9)


class Screen:
    """near_verbatim of many texts against many golds, exact, with prefix filtering: either branch needs the text to
    hold >= ceil(CONTAIN |g|) of a gold's 3-grams g (Jaccard k / (|g| + |t| - k) <= k / |g|), so it holds one of the
    |g| - ceil(CONTAIN |g|) + 1 rarest grams of g; only those are indexed, and each hit is tested in full."""

    def __init__(self, refs: dict[str, Grams]) -> None:
        self.refs = {p: g for p, g in refs.items() if len(g) >= MIN_GRAMS}
        self.too_short = sorted(set(refs) - set(self.refs))     # under MIN_GRAMS 3-grams: not screened
        df: dict[tuple[str, ...], int] = defaultdict(int)
        for g in self.refs.values():
            for x in g:
                df[x] += 1
        self.inv: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for p, g in self.refs.items():
            need = math.ceil(CONTAIN * len(g) - 1e-9)
            for x in sorted(g, key=lambda x: (df[x], x))[:len(g) - need + 1]:
                self.inv[x].append(p)

    def hits(self, g: Grams) -> list[tuple[str, float, float]]:
        """(gold id, Jaccard, the share of the gold's 3-grams the text holds) for every gold text G carries."""
        out = []
        for p in sorted({p for x in g for p in self.inv.get(x, ())}):
            a = self.refs[p]
            if near_verbatim(a, g):
                k = len(a & g)
                out.append((p, round(k / (len(a) + len(g) - k), 3), round(k / len(a), 3)))
        return out
