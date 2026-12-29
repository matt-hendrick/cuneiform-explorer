"""What the sets frozen after the guard's own lists bring to them (IDEAS I-372, I-385): their twin lists and their
museum-number comparisons (cuneiform.evalsets.MUSEUM_BY_SET), read beside benchmark/museum_key_twins_v4.json and the
near-copy lists rather than through new versions of those, which would move every guard at once; and which
frozen sets are not prepared on this data root yet (unprepared: their gold not written to data/gold). Kept out of
cuneiform.evalsets, whose size the strict checks hold. It imports nothing of the package (evalsets imports it): a
caller passes its own benchmark-file lookup (evalsets.bench, which follows evalsets.ROOT)."""
from __future__ import annotations

import json
from collections import Counter
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable
    from pathlib import Path
    from typing import Any


def id_file(bench: Callable[..., Path], name: str) -> set[str]:
    """The ids of the benchmark list NAME (found by BENCH), one per line ('#' lines are its header); a missing file
    stops."""
    p = bench(name, must_exist=False)
    if not p.exists():
        raise FileNotFoundError(f"frozen evaluation list missing: {p} (see benchmark/README.md)")
    return {s.strip() for s in p.read_text(encoding="utf-8").splitlines() if s.strip() and not s.lstrip().startswith("#")}


def nb_cdli_test2_twins(bench: Callable[..., Path]) -> set[str]:
    """The other records of an nb-cdli-test2 object (the eBL fragment whose transliteration is its gold, records sharing
    a museum-number key or the newest same-object rule, firm or possible, eBL fragments carrying its CDLI number) and the
    texts its tablets nearly copy outside training (§69, v5's coverage .8, v6's partial duplicate, against every pool
    text near_copies_v6 reads), frozen in benchmark/nb_cdli_test2_twins_v0.txt with the set (scripts/data/
    nb_cdli_test2.py, IDEAS I-372). BENCH: evalsets.bench."""
    return id_file(bench, "nb_cdli_test2_twins_v0.txt")


# I-510 (the owner's decision of 2026-12-06): near-copies v7's one pair, mc-ob-val2 P346659 ~ P478953 (the Man and his God
# composite), is checked for EVERY mc-ob-val2 read, whatever near-copy list the read names (evalsets.lm_guard_near_copies):
# signlm_ob_4g_v3_mcobv2, the LM built for the set's reads under v6, holds P478953, so such a read stops until the LM is
# rebuilt under v7 or P346659 is left out of the read and reported apart.
MC_OB_VAL2_V7 = "v7"


def mc_ob_val2_v7_pairs(bench: Callable[..., Path], versions: dict[str, str], ids: set[str]) -> dict[str, set[str]]:
    """{mc-ob-val2 tablet (IDS): its copies that near-copies v7 added to v6} (VERSIONS: evalsets.NEAR_COPY_VERSIONS;
    the list's "added"); a missing file stops, unless IDS is empty (no tablet to check: a test's own empty tree)."""
    if not ids:
        return {}
    p = bench(versions[MC_OB_VAL2_V7], must_exist=False)
    if not p.exists():
        raise FileNotFoundError(f"near-copy list missing: {p} (see benchmark/README.md)")
    out: dict[str, set[str]] = {}
    for a in json.loads(p.read_text(encoding="utf-8"))["added"]:
        if a["eval"] in ids:
            out.setdefault(a["eval"], set()).add(a["copy"])
    return out


def mc_ob_val2_v7_note(held: dict[str, set[str]], pairs: dict[str, set[str]]) -> str:
    """What the LM guard adds to its message when the copies it found unexcluded (HELD) include v7's mc-ob-val2 pair
    (PAIRS: mc_ob_val2_v7_pairs); "" otherwise."""
    hit = {t: sorted(c & pairs.get(t, set())) for t, c in sorted(held.items()) if c & pairs.get(t, set())}
    if not hit:
        return ""
    return (f"; I-510: {', '.join(f'{t} ~ {c[0]}' for t, c in hit.items())} is mc-ob-val2's pair in near-copies "
            f"{MC_OB_VAL2_V7}, checked for every mc-ob-val2 read: rebuild the LM under {MC_OB_VAL2_V7}, or leave the "
            "tablet out of the read and report it apart")


# The new periods' frozen val and test (IDEAS I-541 D6, scripts/data/period_sets.py): one file per period holding
# both ("val", "test": evalsets.SPLITS reads them into eval_pids), its "twins" (every other record and near-copy text
# of its tablets: training_exclusions through period_set_twins) and its own museum comparison (evalsets.MUSEUM_BY_SET).
PERIOD_SETS = {"lb": "lb_sets_v1.json", "oakk": "oakk_sets_v1.json", "ed3": "ed3_sets_v1.json",
               "oa": "oa_sets_v1.json", "ach": "ach_sets_v1.json"}
PERIOD_CODES = frozenset(f"{p}-{split}" for p in PERIOD_SETS for split in ("val", "test"))   # their set codes


def period_set_doc(bench: Callable[..., Path], period: str) -> dict[str, Any]:
    """The frozen file of PERIOD's new sets (PERIOD_SETS); a missing file stops."""
    p = bench(PERIOD_SETS[period], must_exist=False)
    if not p.exists():
        raise FileNotFoundError(f"frozen evaluation file missing: {p} (see benchmark/README.md)")
    return json.loads(p.read_text(encoding="utf-8"))


def period_set_twins(bench: Callable[..., Path], code: str | None = None,
                     tablets: set[str] | None = None) -> set[str]:
    """The twins of the new periods' sets (every file of PERIOD_SETS), or of the set CODE alone (its tablets'
    relatives: the file's "relatives" of the tablets its split holds, and their eBL ids); with TABLETS, only those of
    the set's tablets among them (a lineage check of a read that shares some tablets with the set: the D6 lb and ach
    sets hold 89 tablets moved from nb-cdli-test2 and other sets, F-0329). BENCH: evalsets.bench."""
    out: set[str] = set()
    for per in PERIOD_SETS:
        d = period_set_doc(bench, per)
        if code is None:
            out |= set(d["twins"])
            continue
        for split, c in d["codes"].items():
            if c == code:
                for p in (q for q in d[split] if tablets is None or q in tablets):
                    r = d["relatives"][p]
                    out |= set(r["records"]) | set(r["texts"])
                    out |= {e for e in (d["labels"][p].get("ebl_ids") or "").split("; ") if e}
                out -= set(d[split])
    return out


def merge_lm_links(first: dict[str, set[str]], *others: dict[str, set[str]]) -> dict[str, set[str]]:
    """Union links by target without changing cached dictionaries or their sets."""
    merged = dict(first)
    for extra in others:
        for pid, ids in extra.items():
            merged[pid] = merged.get(pid, set()) | ids
    return merged


def period_lm_links(bench: Callable[..., Path], near_text: Callable[[Iterable[str]], bool]
                    ) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """D6 links by queried tablet, kept separate for the LM near-copy and same-object settings.
    Training also drops possible museum matches. The strict LM check uses firm records and explicit aliases."""
    copies: dict[str, set[str]] = {}
    records: dict[str, set[str]] = {}
    for per in PERIOD_SETS:
        doc = period_set_doc(bench, per)
        for pid, rel in doc["relatives"].items():
            texts = {q for q, rules in rel["texts"].items() if near_text(rules)}
            if texts:
                copies.setdefault(pid, set()).update(texts)
            firm = set(rel["records"]) - set(doc["museum_twins_possible"].get(pid, ()))
            firm.update(e for e in (doc["labels"][pid].get("ebl_ids") or "").split("; ") if e)
            if firm:
                records.setdefault(pid, set()).update(firm)
    return copies, records


def held_lm_links(links: dict[str, set[str]], targets: set[str], excluded: set[str],
                  sources: set[str] | None) -> dict[str, set[str]]:
    """Only check the tablets being read. A recorded source pool narrows which links the LM could have used."""
    held = {}
    for pid in targets:
        ids = links.get(pid, set()) - excluded
        if sources is not None:
            ids &= sources
        if ids:
            held[pid] = ids
    return held


def period_lm_note(held: dict[str, set[str]], links: dict[str, set[str]]) -> str:
    if any(ids & links.get(pid, set()) for pid, ids in held.items()):
        return " Includes an I-541 D6 link recorded in the period's frozen set."
    return ""


def add_records(twins: dict[str, set[str]], records: list[dict[str, Any]], key: str) -> dict[str, set[str]]:
    """TWINS with every museum-comparison record's KEY ("museum_twins", or "museum_twins_possible" where a set's
    comparison read hedged links; optional) added, the records of evalsets._museum_by_set."""
    for k, v in ((k, v) for x in records for k, v in (x.get(key) or {}).items()):
        twins.setdefault(k, set()).update(v)
    return twins


def unprepared(frozen: Iterable[tuple[str, str, Collection[str], str]], gold: Path, no_gold: Iterable[str], who: str) -> set[str]:
    """The frozen sets (FROZEN: evalsets.frozen_sets()) none of whose tablets (NO_GOLD aside) has a gold file under
    GOLD: frozen with their gold in the set file or the corpus, their prepare step (which writes data/gold) not run on
    this data root (mc-ob-val2 and nb-cdli-test2 on 2026-12-02, IDEAS I-395). WHO, a reader of every frozen-set gold
    that leaves them out, is named with them on stderr."""
    skip = set(no_gold)
    frozen = list(frozen)
    held = Counter(p for _c, _r, ids, _s in frozen for p in set(ids))
    out = []
    for c, _r, ids, _s in frozen:
        # a set's own tablets say whether it is prepared: a tablet another set holds too (I-541 D6's seeds, whose
        # NB set wrote their gold) has its gold from that set's prepare step
        own = [p for p in ids if held[p] == 1] or list(ids)
        if own and not any((gold / f"{p}.atf").exists() for p in own if p not in skip):
            out.append(c)
    out.sort()
    if out:
        print(f"{who}: {', '.join(out)} not prepared on this data root (no tablet's gold under {gold}): left out "
              "until their prepare step writes it", file=sys.stderr)
    return set(out)
