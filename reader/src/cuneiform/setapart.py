"""Frozen report-apart pairs per set, and the near-copy map the lineage guard reads (IDEAS I-392).

Until 2026-12-02 the lineage guard read near-copy lists v1 and v3 only; it now reads every list up to the newest
(evalsets.LINEAGE_TEXT_COPIES, cumulative: near_map). The copies it then saw in the readers' lineages (lists v2,
v4-v6) were frozen per set as (copy, tablet) PAIRS (benchmark/reports/report_apart_i392/README.json, with the
tablets in <set>.txt; 1ade4ae195:scripts/studies/i392_lineage_newest.py freeze). The guard (evalsets.lineage_problem) lets a
near-copy hit through only when the hit's text is a frozen copy of every tablet read it copies (pass_pairs): on a
carved-out set instead of stopping, on an older set instead of warning, and always with a WARNING naming the hits and
the lists (warn). Any other copy, of a listed tablet or not, still stops (rule 4). The pass changes no measurement:
how a comparison treats those tablets stays each job's own choice (EXCLUDE, report-apart lists, LINEAGE_APART); a
read records what the guard passed in config.json ("set_report_apart": record) as information only.
This module imports nothing of the package (evalsets imports it; it passes the file resolver and the list reader)."""
from __future__ import annotations

import hashlib
import json
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any
    from collections.abc import Callable, Iterable
    from pathlib import Path

APART = "report_apart_i392"            # the frozen folder (benchmark/index.json): <set>.txt and README.json
SET_REPORT_APART = ("mb-kassite-val", "na-val", "na-valv2", "na-test", "nb-cdli-val", "ob-genres", "mc-ob-test",
                    "mc-ob-test1", "nb-ebl-test", "nb-cdli-test")
_NEAR: dict[tuple[str, Callable[[str], dict[str, set[str]]], str], dict[str, set[str]]] = {}


def near_map(reader: Callable[[str], dict[str, set[str]]], versions: list[str], upto: str,
             root: Path) -> dict[str, set[str]]:
    """{evaluation id: near-copies} of every list in VERSIONS up to UPTO, cumulative, each read by READER
    (evalsets.lm_near_copies). Cached per version, reader and checkout ROOT (a test may substitute either); the caller
    must not change the result. A version that is not recorded stops (rule 4)."""
    if upto not in versions:
        raise ValueError(f"near-copy list {upto!r} is not recorded ({versions}): the lineage guard cannot read it")
    key = (upto, reader, str(root))
    if key not in _NEAR:
        out: dict[str, set[str]] = {}
        for v in versions[:versions.index(upto) + 1]:
            for e, c in reader(v).items():
                out.setdefault(e, set()).update(c)
        _NEAR.clear()
        _NEAR[key] = out
    return _NEAR[key]


def frozen_pairs(codes: Iterable[str], resolve: Callable[[str], Path]) -> tuple[set[tuple[str, str]], list[str]]:
    """({(copy, tablet)} frozen for these set codes, the lists' names), each file found by RESOLVE (evalsets: bench,
    and a missing file stops). A set's <set>.txt must hold exactly the tablets its README.json pairs name (rule 4)."""
    codes = [c for c in codes if c in SET_REPORT_APART]
    if not codes:
        return set(), []
    sets = json.loads(resolve(f"{APART}/README.json").read_text(encoding="utf-8"))["sets"]
    pairs, names = set[tuple[str, str]](), list[str]()
    for c in codes:
        listed = set(resolve(f"{APART}/{c}.txt").read_text(encoding="utf-8").split())
        if listed != set(sets[c]):
            raise ValueError(f"{APART}/{c}.txt and README.json disagree on {sorted(listed ^ set(sets[c]))[:5]}")
        pairs |= {(copy, t) for t, e in sets[c].items() for copy in e["pairs"]}
        names.append(f"{APART}/{c}.txt")
    return pairs, names


def pass_pairs(near: dict[str, set[str]], links: dict[str, set[str]], read: set[str],
               pairs: set[tuple[str, str]]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """(the near-copy hits NEAR {key: ids} left, {hit id: tablets read it copies} passed): a hit passes when it links
    to at least one tablet read (LINKS, evalsets.lineage_links) and is a frozen copy (PAIRS) of every one of them."""
    over: dict[str, set[str]] = {}
    for i in set().union(set(), *near.values()):
        t = links.get(i, set()) & read
        if t and all((i, x) in pairs for x in t):
            over[i] = t
    return {k: v - set(over) for k, v in near.items() if v - set(over)}, over


def passes(near: dict[str, set[str]], links: Callable[[], dict[str, set[str]]], read: set[str], codes: Iterable[str],
           resolve: Callable[[str], Path]) -> tuple[dict[str, set[str]], dict[str, set[str]], list[str]]:
    """(near-copy hits left, {hit id: tablets read} passed, the lists' names) for the guarded sets CODES read: the
    frozen pairs (frozen_pairs) applied by pass_pairs, LINKS (evalsets.lineage_links) computed only when a list
    applies."""
    pairs, names = frozen_pairs(codes, resolve)
    if not pairs:
        return near, {}, []
    left, over = pass_pairs(near, links(), read, pairs)
    return left, over, names


def warn(name: str, sets: str, over: dict[str, set[str]], lists: Iterable[str]) -> None:
    """Print what the frozen pairs passed for model NAME on SETS (nothing when they passed nothing)."""
    if over:
        print(f"WARNING: {name}: the frozen report-apart pairs of {sets} ({', '.join(sorted(lists))}; IDEAS I-392) "
              "pass the near-copy hits " + "; ".join(f"{i} (a copy of {', '.join(sorted(t))})"
                                                     for i, t in sorted(over.items()))
              + ": report those tablets apart as the job states (the guard changes no measurement)", file=sys.stderr)


def record(over: dict[str, set[str]], lists: Iterable[str]) -> dict[str, Any] | None:
    """config.json "set_report_apart" of a read whose near-copy hits the frozen pairs passed (OVER), or None: the
    lists, the SHA-1 of the pairs passed, {hit id: tablets read} and those tablets. Information only."""
    if not over:
        return None
    flat = sorted(f"{i}\t{t}" for i, ts in over.items() for t in ts)
    return {"lists": sorted(lists), "pairs_sha1": hashlib.sha1("\n".join(flat).encode()).hexdigest(),
            "overridden": {i: sorted(t) for i, t in sorted(over.items())},
            "tablets": sorted(set().union(*over.values()))}
