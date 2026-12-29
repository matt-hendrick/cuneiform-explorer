"""The other ids of a text (IDEAS I-474, rule 8 of the I-470 review): an eBL fragment id and the CDLI P-number it
carries name one object, and face sets, lists and LMs name a tablet by either. A guard that matches ids literally lets an
excluded text train under its other id: P238241 (a museum-number twin of nb-ebl-test's K.2936) was on the exclusion
lists while faces_nb3vf2 holds it as K.3013, the id the trunk W trains on.

The alias table (ALIASES_FILE, benchmark/guards/id_aliases_v1.json; `scripts/data/build_guard_tables.py aliases`, rebuilt and
compared by a slow test) holds the eBL fragment -> P-number links of the eBL export (externalNumbers.cdliNumber) and of
the eBL photo selections (their "cdli" field, evalsets.ebl_cdli_of). An object is a P-number with every fragment that
carries it (a join of two fragments under one P-number is one object: K.5174 and K.18655 both carry P238374).
Museum-number matches between different records are not aliases here: they are evalsets' museum twins (a list with its
own rule and version).

The table is a property of the corpus, not of an evaluation tree: it is read from this package's repository, so a test
that points evalsets.ROOT at a fixture tree still reads the real one (its fake ids have no aliases)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cuneiform.paths.data_root import REPO

if TYPE_CHECKING:
    from collections.abc import Iterable

ALIASES_VERSION = "v1"
ALIASES_FILE = "id_aliases_v1.json"     # benchmark/guards: {"links": [[ebl id, P-number], ...], "sources": ...}

_LOADED: dict[str, dict[str, set[str]]] = {}


def aliases_path() -> Path:
    from .paths import repo_files as BF
    return BF.benchmark_path(ALIASES_FILE, REPO, must_exist=True)


def groups(links: Iterable[tuple[str, str]]) -> dict[str, set[str]]:
    """{id: every id of its object, itself included} from (eBL id, P-number) links: a P-number and every fragment
    carrying it. A fragment carrying two P-numbers joins both (one object catalogued twice)."""
    adj: dict[str, set[str]] = defaultdict(set)
    for a, b in links:
        adj[a].add(b)
        adj[b].add(a)
    out: dict[str, set[str]] = {}
    for start in adj:
        if start in out:
            continue
        comp, todo = {start}, [start]
        while todo:
            for n in adj[todo.pop()]:
                if n not in comp:
                    comp.add(n)
                    todo.append(n)
        for n in comp:
            out[n] = comp
    return out


def load(path: Path | None = None) -> dict[str, set[str]]:
    """{id: its object's ids} of the frozen table; a missing file stops the caller (rule 4)."""
    p = aliases_path() if path is None else Path(path)
    ck = str(p.resolve())
    if ck not in _LOADED:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("version") != ALIASES_VERSION:
            raise ValueError(f"{p}: version {d.get('version')!r}, this module reads {ALIASES_VERSION}")
        _LOADED[ck] = groups((a, b) for a, b in d["links"])
    return _LOADED[ck]


def close(ids: Iterable[str], table: dict[str, set[str]] | None = None) -> set[str]:
    """IDS with every other id of their objects."""
    table = load() if table is None else table
    ids = set(ids)
    return ids.union(*(table[i] for i in ids if i in table))


def others(ids: Iterable[str], table: dict[str, set[str]] | None = None) -> set[str]:
    """The other ids of IDS' objects, less IDS."""
    ids = set(ids)
    return close(ids, table) - ids


def build(export_links: Iterable[tuple[str, str]], selection_links: dict[str, str]) -> dict[str, Any]:
    """The file's content from the eBL export's links and the photo selections' {eBL id: P-number}."""
    exp = sorted(set(export_links))
    sel = sorted(set(selection_links.items()))
    links = sorted(set(exp) | set(sel))
    g = groups(links)
    sizes = defaultdict(int)
    for comp in {frozenset(c) for c in g.values()}:
        sizes[len(comp)] += 1
    return {"version": ALIASES_VERSION, "sources": {"ebl_export_cdliNumber": len(exp), "ebl_selection_cdli": len(sel)},
            "n_links": len(links), "object_sizes": dict(sorted(sizes.items())), "links": [list(x) for x in links]}
