"""The near-copy check of candidate texts against every frozen or evaluation text (FINDINGS §69, IDEAS I-219, I-412):
frozen_texts gathers the references' C-ATF (the scored gold under the data root, else CDLI, else eBL; an id with no text
stops), near_copy_hits lists the candidates that nearly copy one (sign 3-gram Jaccard >= .8, or containment >= .8 when
the shorter text has >= 20 3-grams). Moved from scripts/studies/mb_gold_census.py (IDEAS I-527), which the set builders
used to import by path; that study keeps its census of MB gold."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from cuneiform.errors import GuardError
from cuneiform.paths.data_root import data_dir


def frozen_texts(ids: set[str], tx: dict[str, str]) -> dict[str, str]:
    """C-ATF of every frozen-set id of IDS: the scored gold (<data root>/gold), else CDLI, else eBL. An id with none
    stops (rule 4, IDEAS I-412: until then it was left out of the near-copy check unsaid; and the gold was read from
    the working directory's data/gold, so a run outside the main checkout fell back to CDLI's text for the eBL ids,
    or to none: 483 of 6,455 on 2026-12-06)."""
    ebl: dict[str, str] = {}
    for f in sorted((data_dir() / "ext").glob("ebl_photos*/*texts.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                ebl.setdefault(r["pid"], r["atf"])
    gold = data_dir() / "gold"
    out = {i: (g.read_text(encoding="utf-8", errors="replace") if (g := gold / f"{i}.atf").exists()
               else tx.get(i) or ebl.get(i) or "") for i in ids}
    if miss := sorted(i for i, t in out.items() if not t):
        raise GuardError(reason=f"{len(miss)} frozen or evaluation ids with no text to check near-copies against: "
                                f"{miss[:5]} (rule 4)", guard="near-copy-text", ids=tuple(miss))
    return out


def near_copy_hits(cands: dict[str, str], ref: dict[str, str]) -> tuple[dict[str, list[str]], list[str]]:
    """({candidate: frozen ids it nearly copies}, candidates the parser refused): sign 3-gram Jaccard >= .8, or
    containment >= .8 when the shorter text has >= 20 3-grams (FINDINGS §69). A reference text the parser refuses
    stops with the parser's error (rule 4, IDEAS I-412: until then it was left out of the comparison unsaid, so nothing
    could be found to copy it; none of mb_round's 6,442 references was refused on 2026-12-06)."""
    from cuneiform.near_dup_grams import MIN_GRAMS, grams_from_atf
    def grams(texts: dict[str, str]) -> tuple[dict[str, frozenset[tuple[str, ...]]], list[str]]:
        out, bad = dict[str, frozenset[tuple[str, ...]]](), list[str]()
        for k, t in texts.items():
            try:
                g = grams_from_atf(t, k)
            except Exception:                           # noqa: BLE001  (returned to the caller, who reports it)
                bad.append(k)
                continue
            if len(g) >= MIN_GRAMS:
                out[k] = g
        return out, bad
    cg, bad = grams(cands)
    rg = {k: g for k, t in ref.items() if len(g := grams_from_atf(t, k)) >= MIN_GRAMS}   # a refusal stops (I-412)
    inv = defaultdict(set)
    for k, g in rg.items():
        for x in g:
            inv[x].add(k)
    hits: dict[str, list[str]] = {}
    for k, g in cg.items():
        shared = Counter(j for x in g for j in inv.get(x, ()))
        h = []
        for j, n in shared.items():
            a, b = len(g), len(rg[j])
            if n / (a + b - n) >= .8 or (min(a, b) >= 20 and n / min(a, b) >= .8):
                h.append(j)
        if h:
            hits[k] = sorted(h)
    return hits, bad
