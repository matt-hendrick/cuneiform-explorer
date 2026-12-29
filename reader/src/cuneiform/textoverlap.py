"""The frozen sets' text-overlap rule, guard v3 (IDEAS I-474; its second rule-7 review, 2026-12-05).

The composition keys (cuneiform.compositions) name relatives by catalogue metadata alone: a keyed exemplar that shares
nothing with a frozen tablet's gold is excluded for nothing, and an exemplar no catalogue links (most Old Babylonian
school tablets), a sibling composition or a short formulaic text that carries the gold passes. The rule measures text:

  4-grams    sign 4-grams of a protected gold, ACROSS lines (each line closed by the token BREAK); short lines count,
             so a lexical list's one- to three-sign entries are measured (59-69% of the OB sets' gold signs sit in
             lines under four signs)
  rarity     a 4-gram's holders in the pool. For a KEYED relative (a text sharing a composition key with the gold's
             tablet) the holders are counted OUTSIDE the composition's own key group (v3): a line every exemplar of a
             widely copied composition holds is that composition's text, not a shared formula (v2 counted the
             exemplars themselves, so a composition with more than RARE_MAX exemplars was invisible: the 2026-12-05
             review found +1,403 texts covering half a gold at a cap of 100, e.g. Sennacherib exemplars of na-test's
             P424605). For any other text, the holders in the whole pool.
  keyed      a keyed relative sharing >= KEYED_MIN 4-grams of rarity <= RARE_MAX with the gold
  contained  any text whose shared 4-grams of rarity <= RARE_MAX cover >= CONTAIN of the gold's signs, or whose shared
             4-grams of rarity <= HI_MAX cover >= HI_CONTAIN of them (v3: a near-whole copy built of 4-grams that up
             to HI_MAX texts hold; a cap of 1,000 is dominated by formulae, coverage 1.0 of short receipts)
  face       a pair that is keyed or contained AND whose shared 4-grams cover >= MIN_SIGNS of the gold's signs (v3: a
             tiny gold, or one 4-gram of mostly line breaks, takes no whole text out of the face builds; v2 excluded
             464 texts on <= 1 shared 4-gram and 504 only by containment of a gold of <= 8 signs)
  lm         every keyed or contained pair, face or not: the sign-LM builds drop each line of the text that a shared
             4-gram of the rule touches (dropped(), on the LM's own parse); a face can only be cut whole

The pool is what training can hold: the corpus texts of a CDLI snapshot and the face sets' targets the builder names
(recorded in the file). Nothing here knows an evaluation list: the caller gives the golds. pairs() measures once; decide()
applies a Rule, so the record's sensitivity table (87913c091f:scripts/studies/i474_guard_sensitivity.py) reuses one measurement."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .evalrefs import base_id

if TYPE_CHECKING:
    from collections.abc import Collection, Container, Iterable, Mapping

Gram = tuple[str, ...]
BREAK = "|"
N = 4


@dataclass(frozen=True)
class Rule:
    rare_max: int = 20        # the 2026-12-05 review's rarity cut: a 4-gram of a few texts is no shared formula
    keyed_min: int = 3        # a keyed relative is out when it shares this many rare 4-grams with the gold
    contain: float = 0.5      # any text is out when its rare 4-grams cover half of the gold's signs
    hi_max: int = 100         # v3: ... or when its 4-grams held by up to hi_max texts cover hi_contain of them
    hi_contain: float = 0.8
    min_signs: int = 8        # v3: a whole text leaves the face builds only when it covers this many gold signs


RULE = Rule()                  # the rule in force (frozen_relatives v3; the record's sensitivity table chose it)
SCAN_MAX = 200                 # pairs() keeps the 4-grams held by up to this many pool texts (the largest cap tested)


def flat(lines: Iterable[list[str]]) -> list[str]:
    """The lines' signs, each line closed by BREAK (empty lines dropped)."""
    out: list[str] = []
    for ln in lines:
        if ln:
            out += [*ln, BREAK]
    return out


def grams(seq: list[str]) -> set[Gram]:
    return {tuple(seq[i:i + N]) for i in range(len(seq) - N + 1)}


def n_signs(seq: list[str]) -> int:
    return sum(x != BREAK for x in seq)


def covered(seq: list[str], gs: Container[Gram]) -> int:
    """How many of SEQ's signs (BREAK aside) sit inside an N-gram of GS."""
    mark = [False] * len(seq)
    for i in range(len(seq) - N + 1):
        if tuple(seq[i:i + N]) in gs:
            mark[i:i + N] = [True] * N
    return sum(m for x, m in zip(seq, mark) if x != BREAK)


def coverage(seq: list[str], gs: Container[Gram]) -> float:
    """The share of SEQ's signs (BREAK aside) inside an N-gram of GS."""
    n = n_signs(seq)
    return covered(seq, gs) / n if n else 0.0


def dropped(lines: list[list[str]], gs: Container[Gram]) -> set[int]:
    """The indices of LINES (a text's non-empty lines, in order) that an N-gram of GS touches, across the breaks."""
    seq: list[str] = []
    pos: list[int] = []
    for i, ln in enumerate(lines):
        seq += [*ln, BREAK]
        pos += [i] * len(ln) + [-1]
    hit = {pos[j] for i in range(len(seq) - N + 1) if tuple(seq[i:i + N]) in gs for j in range(i, i + N)}
    hit.discard(-1)
    return hit


def want(golds: Mapping[str, list[str]]) -> dict[Gram, set[str]]:
    """{4-gram of a gold (flat()): the golds holding it}."""
    out: dict[Gram, set[str]] = defaultdict(set)
    for t, seq in golds.items():
        for g in grams(seq):
            out[g].add(t)
    return dict(out)


def scan(wanted: Mapping[Gram, set[str]], pool: Iterable[tuple[str, list[list[str]]]]
         ) -> tuple[Counter[Gram], dict[str, tuple[Gram, ...]], list[str]]:
    """(texts of POOL holding each wanted 4-gram, {text: the wanted 4-grams it holds (distinct, a tuple)} of the texts
    holding any, every text id of the pool in order): one pass, so the pool need not sit in memory. A text id seen
    twice counts once (the first is kept). A distinct text of an id under its own key ("<id>~<k>", evalrefs.keyed:
    build_guard_tables' pool of every distinct text, I-639) is a text of its own in HITS, but its id holds a 4-gram once
    in N whichever of its texts hold it (the rarity counts ids, as before).
    Memory (I-541: a pool measured against D6's golds passed 4 GB): a hit is a tuple of WANTED's own 4-gram objects (no
    set table, no new tuple per text), and the 4-grams an id already counted are kept apart (HELD) only once a second
    text of the id appears."""
    n: Counter[Gram] = Counter()
    hits: dict[str, tuple[Gram, ...]] = {}
    seen: dict[str, None] = {}
    held: dict[str, frozenset[Gram]] = {}       # the wanted 4-grams an id with several texts already counted in N
    canon = {g: g for g in wanted}
    for q, ls in pool:
        if q in seen:
            continue
        seen[q] = None
        hit = frozenset(canon[g] for g in grams(flat(ls)) if g in canon)
        if hit:
            b = base_id(q)
            before = held.get(b)
            if before is None and q != b and b in hits:
                before = frozenset(hits[b])
            n.update(hit if before is None else hit - before)
            if q != b or b in held:
                held[b] = hit if before is None else before | hit
            hits[q] = tuple(hit)
    return n, hits, list(seen)


@dataclass(frozen=True)
class Pair:
    """One (gold, text) sharing 4-grams: the shared 4-grams with their rarity (holders outside the key group for a
    keyed text, in the whole pool otherwise), held by at most SCAN_MAX for an unkeyed text."""
    gold: str
    text: str
    keyed: bool
    shared: tuple[tuple[Gram, int], ...]


def pairs(golds: Mapping[str, list[str]], wanted: Mapping[Gram, set[str]], n: Mapping[Gram, int],
          hits: Mapping[str, Collection[Gram]], keyed: Mapping[str, Collection[str]]) -> Iterable[Pair]:
    """Every (gold, text) pair of the scan that a rule up to SCAN_MAX can decide on. KEYED {gold: its composition
    relatives}: their 4-grams are counted outside the group (n less the group's own holders), any holder count kept.
    A keyed relative's further distinct texts ("<id>~<k>", I-639) are keyed too, and the group's holders are counted
    per id (as n is: scan)."""
    # each (gold, text, 4-gram) is met once (a hit is distinct): lists, not sets (I-541: memory)
    per: dict[str, dict[str, list[Gram]]] = defaultdict(lambda: defaultdict(list))
    more: dict[str, list[str]] = defaultdict(list)            # id -> its variant keys in the scan's hits
    for q, hs in hits.items():
        if base_id(q) != q:
            more[base_id(q)].append(q)
        for g in hs:
            if n[g] <= SCAN_MAX:
                for t in wanted[g]:
                    per[t][q].append(g)
    for t, seq in golds.items():
        mine = grams(seq)
        group, inside = _keyed_group(keyed.get(t, ()), hits, more, mine)
        for q in group:
            sh = mine.intersection(hits[q])
            yield Pair(t, q, True, tuple(sorted((g, n[g] - inside[g]) for g in sh)))
        gs = set(group)
        for q, sh in per.get(t, {}).items():
            if q not in gs:
                yield Pair(t, q, False, tuple(sorted((g, n[g]) for g in sh)))


def _keyed_group(rel: Collection[str], hits: Mapping[str, Collection[Gram]], more: Mapping[str, list[str]],
                 mine: set[Gram]) -> tuple[list[str], Counter[Gram]]:
    """(the texts in the pool of the keyed relatives REL: each id's first text, then its further ones (MORE), the
    gold's 4-grams MINE the group holds, counted once per id)."""
    group = [x for q in rel for x in ([q] if q in hits else []) + list(more.get(q, []))]
    held: dict[str, set[Gram]] = defaultdict(set)             # id -> the gold's 4-grams its texts hold
    for q in group:
        held[base_id(q)] |= mine.intersection(hits[q])
    inside: Counter[Gram] = Counter()
    for gs in held.values():
        inside.update(gs)
    return group, inside


def decide(p: Pair, seq: list[str], rule: Rule = RULE) -> tuple[str, frozenset[Gram], bool] | None:
    """(why: "keyed" | "contained" | "keyed+contained", the 4-grams whose lines an LM drops, whether the text leaves the
    face builds) for pair P of gold SEQ, or None when the rule leaves it in."""
    rare = frozenset(g for g, r in p.shared if r <= rule.rare_max)
    hi = frozenset(g for g, r in p.shared if r <= rule.hi_max)
    is_keyed = p.keyed and len(rare) >= rule.keyed_min
    low = coverage(seq, rare) >= rule.contain if rare else False
    high = coverage(seq, hi) >= rule.hi_contain if hi else False
    if not (is_keyed or low or high):
        return None
    used = rare | hi if high else rare
    why = "+".join(w for w, ok in (("keyed", is_keyed), ("contained", low or high)) if ok)
    return why, used, covered(seq, used) >= rule.min_signs


def texts(golds: Mapping[str, list[str]], prs: Iterable[Pair], rule: Rule = RULE
          ) -> tuple[dict[str, dict[str, str]], dict[str, set[Gram]]]:
    """({gold: {text it takes out of the face builds: why}}, {text: the 4-grams whose lines the LM builds drop}) of the
    pairs PRS under RULE (decide)."""
    out: dict[str, dict[str, str]] = defaultdict(dict)
    shared: dict[str, set[Gram]] = defaultdict(set)
    for p in prs:
        d = decide(p, golds[p.gold], rule)
        if d is None:
            continue
        why, used, face = d
        shared[p.text] |= used
        if face:
            out[p.gold][p.text] = why
    return dict(out), dict(shared)
