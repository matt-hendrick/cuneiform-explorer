"""The same-composition rule of the NB CDLI test's de-duplication (IDEAS I-093, FINDINGS §86), which the set builders
share: two tablets are one composition when the Jaccard overlap of their sign 3-gram sets is >= JACC, or when the
smaller one's 3-grams are >= CONT contained in the other (partial exemplars; the smaller needs >= 30 3-grams), taken
transitively (groups). Checked by hand on 2026-11-24: containment .3-.5 joins formulaic archival texts (the NB Larsa
archive), which are different documents, so CONT is .6. Moved from scripts/data/nb_cdli_dedup.py (IDEAS I-527), which
the set builders used to import by path; that script keeps the freeze of benchmark/nb_cdli_test_v1.json."""
import hashlib
import re
from collections.abc import Container, Mapping, Sequence
from typing import cast

from cuneiform import atf as A

JACC = 0.5
CONT = 0.6


def grams(text: str) -> set[tuple[str, ...]]:
    s = [x.sign for x in A.parse(text).signs() if x.visible]
    return {tuple(s[i:i + 3]) for i in range(len(s) - 2)}


def jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    return len(a & b) / max(1, len(a | b))


def object_type(text: str) -> str:
    m = re.search(r"^@object\s+(\S+)", text, re.M)
    return cast("str", m.group(1)).lower() if m else "tablet"


def same(a: set[tuple[str, ...]], b: set[tuple[str, ...]], thr: float = JACC, cont: float = CONT) -> bool:
    if not a or not b:
        return False
    small = min(len(a), len(b))
    return jaccard(a, b) >= thr or (small >= 30 and len(a & b) / small >= cont)


def groups(pids: Sequence[str], gr: Mapping[str, set[tuple[str, ...]]], thr: float = JACC, cont: float = CONT,
           has_photo: Container[str] | None = None) -> list[list[str]]:
    """Connected components of the graph with an edge where two tablets are the same composition (same())."""
    parent = {p: p for p in pids}

    def find(p: str) -> str:
        while parent[p] != p:
            parent[p] = parent[parent[p]]; p = parent[p]
        return p
    for i, a in enumerate(pids):
        for b in pids[i + 1:]:
            if same(gr[a], gr[b], thr, cont):
                parent[find(a)] = find(b)
    out = {}
    for p in pids:
        out.setdefault(find(p), []).append(p)
    def key(p: str) -> tuple[bool, str]:
        return (has_photo is not None and p not in has_photo, hashlib.sha1(p.encode()).hexdigest())
    return sorted((sorted(g, key=key) for g in out.values()), key=lambda g: g[0])
