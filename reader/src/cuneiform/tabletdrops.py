"""The record of every tablet a face build leaves out (IDEAS I-402, rule 4): <face set>/tablet_drops.jsonl.

One row per tablet of the build's id list that gave no sample (samples 0: left out) or lost a face (samples > 0:
partial), sorted by id: {"pid", "samples", "reasons"}; reasons are the builder's own words (build_face_dataset.py:
the exclusions, no gold text, max_tablets, the routing to the other set, and each face's drop). The builder writes it
with every set from I-402 on; 9d1c3c36fa:scripts/data/tablet_drops_backfill.py reconstructs it for the sets built before, and
writes <face set>/tablet_drops.meta.json beside it saying how (a file the builder wrote has no meta file: drops.json
"tablet_drops" is its summary). The registry reads both (registry._t_face_drops, tabletdrops.frame_rows): a tablet offered to a build and
left out with a reason counts as "dropped by <set>: <reason>", never as a free photo-text pair (but not a tablet
no build tried: NOT_DROPPED, one out of the build's genre scope: out_of_scope, or a backfill row tablet_drops_backfill.py could not reproduce).
The same holds one step before a build (IDEAS I-412): python -m cuneiform.ur3_source_merge merges the Ur III photo dirs
into the one list a build reads (data/train_ur3_d) and records each tablet it refuses in OUT/merge.json "left_out"
({reason: {"n", "by_source", "pids"}}); the registry reads it as rows of the merged list (face_set train_ur3_d, source
merge), so a refused photo (a detail photo whose two faces do not pass pair_ok) is "dropped by train_ur3_d: <reason>",
not free (before I-412 the ~1,000 refused train_ur3_detail tablets counted as new pairs). A tablet the merge refused for
its genre alone (MERGE_GENRE: outside the build's genre scope, I-207) is out of scope, not dropped (owner, I-450,
2026-12-03): nothing was wrong with its photo or text, so a wider-genre build sees it as free (not_dropped); a modern
fake (FAKE) stays dropped, since no build takes one. The rows and their reasons are unchanged: only their category.

Before I-402 the builder's routing skip was silent: a single-column build returned nothing for a multi-column tablet
(faces_nb3 indexed 739 tablets fewer than it was offered, with no reason), and the registry counted such tablets as
new trainable pairs (I-300: 1,321 Ur III, 607 NB, 181 OB, 306 NA offered before and in no face set)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform.paths import job_output as JO

if TYPE_CHECKING:
    from collections.abc import Collection, Container

FILE = "tablet_drops.jsonl"
META = "tablet_drops.meta.json"

EXCLUDED = ("left out by the build's exclusions (an evaluation tablet, its twin or near-copy, or an eBL fragment "
            "sharing a CDLI or museum number with one)")
NO_TEXT = "no gold text in the build's texts"
BEYOND_MAX = "beyond the build's max_tablets"
ROUTED_MULTI = "multi-column tablet: a single-column build leaves it to the column set (COLUMNS=1)"
ROUTED_SINGLE = "single-column tablet: a column build (COLUMNS=1) leaves it to the single-column set"
ROUTED = (ROUTED_MULTI, ROUTED_SINGLE)
MERGE = "merge.json"              # a merged photo list's record (merge_ur3_sources.py): its "left_out"
MERGE_NO_TEXT = "no text"         # merge_ur3_sources.py's reason for a tablet with no text: no build was offered it
NOT_DROPPED = (NO_TEXT, BEYOND_MAX, MERGE_NO_TEXT)   # reasons of a tablet no build tried: not "dropped" (registry)
MERGE_GENRE = "genre {!r} outside the scope"   # merge_ur3_sources.py's reason for a genre the build's scope leaves out
FAKE = "fake (modern)"                         # the catalogue genre of a modern fake: never taken, so dropped


def merge_genre(genre: str) -> str:
    """merge_ur3_sources.py's reason for a tablet of the catalogue GENRE outside the build's scope ('(none)' when empty)."""
    return MERGE_GENRE.format(genre or "(none)")


def out_of_scope(reason: str) -> bool:
    """Whether REASON is a genre refusal (merge_genre of any genre but FAKE): out of scope, not dropped (I-450)."""
    pre, post = MERGE_GENRE.split("{!r}")
    return reason.startswith(pre) and reason.endswith(post) and reason != merge_genre(FAKE)


def not_dropped(reason: str) -> bool:
    """Whether a left-out tablet's REASON says it is not dropped: no build tried it (NOT_DROPPED) or its genre is out
    of the build's scope (out_of_scope). not_dropped_sql is the same test in SQL (the registry's)."""
    return reason in NOT_DROPPED or out_of_scope(reason)


def not_dropped_sql(col: str) -> str:
    """not_dropped as a SQL (DuckDB) condition on the reason column COL."""
    def q(x: str) -> str:
        return "'" + x.replace("'", "''") + "'"
    pre, post = MERGE_GENRE.split("{!r}")
    return (f"({col} IN ({', '.join(q(x) for x in NOT_DROPPED)}) OR (starts_with({col}, {q(pre)}) AND "
            f"ends_with({col}, {q(post)}) AND {col} <> {q(merge_genre(FAKE))}))")


class TabletDropsError(ValueError):
    """A tablet_drops file that cannot be read as written (rule 4)."""


def offered(raw: list[str], excl: Collection[str], tx: Container[str]) -> tuple[list[str], dict]:
    """(the ids a build works on, {id: (0, [reason])} of those it leaves out before any work) of the id list RAW, in
    its order, each id once: an excluded id (EXCLUDED), then one with no gold text (NO_TEXT). The ids are those the
    builder always took (`i not in excl and i in tx`); I-402 adds the record of the rest."""
    ids, left = [], {}
    for i in dict.fromkeys(raw):
        if i in excl:
            left[i] = (0, [EXCLUDED])
        elif i not in tx:
            left[i] = (0, [NO_TEXT])
        else:
            ids.append(i)
    return ids, left


def rows_of(left: dict) -> list[dict]:
    """FILE rows of {id: (samples, [reasons])}, sorted by id. A row with no reason stops (rule 4)."""
    out = []
    for p, (n, why) in sorted(left.items()):
        if not why:
            raise TabletDropsError(f"{p}: a tablet drop row with no reason")
        out.append({"pid": p, "samples": n, "reasons": list(why)})
    return out


def summary(rows: list[dict]) -> dict:
    """drops.json "tablet_drops": the file, the tablets left out (no sample) by their first reason, and the tablets
    that gave samples but lost a face (partial). The builder adds "offered" (the id list's distinct ids)."""
    out = [r for r in rows if r["samples"] == 0]
    return {"file": FILE, "left_out": len(out), "partial": len(rows) - len(out),
            "left_out_by_first_reason": dict(Counter(r["reasons"][0] for r in out).most_common())}


def write(d: str | Path, left: dict) -> dict:
    """D/FILE (written whole, then renamed) and its summary. Inside a GPU job: refused in its worktree outside data/
    runs/ logs/ (job_output.guard_output, IDEAS I-488)."""
    JO.guard_output(Path(d) / FILE)
    rows = rows_of(left)
    tmp = Path(d) / f"{FILE}.tmp"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    tmp.replace(Path(d) / FILE)
    return summary(rows)


def read(d: str | Path) -> list[dict] | None:
    """The rows of D/FILE, or None when the set has none (built before I-402 and not backfilled). A malformed row
    stops (TabletDropsError)."""
    f = Path(d) / FILE
    if not f.exists():
        return None
    out: list[dict] = []
    for k, ln in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        out.append(_row(ln, f"{f}:{k}"))
    return out


def _row(ln: str, where: str) -> dict:
    """One FILE row of the line LN, or TabletDropsError naming WHERE."""
    try:
        r = json.loads(ln)
        if isinstance(r["pid"], str) and isinstance(r["samples"], int) and r["reasons"] and \
                all(isinstance(x, str) for x in r["reasons"]):
            return r
    except (ValueError, KeyError, TypeError):
        pass
    raise TabletDropsError(f"{where}: not a tablet drop row: {ln[:120]!r}")


def frame_rows(f: str | Path, name: str) -> list[tuple]:
    """(set NAME, pid, samples, reasons joined with " | ", source) of F for the registry's face_drops table: a set's
    FILE, source backfill when its dir holds META (reconstructed), else builder; or a merged photo list's MERGE
    (merge_rows, source merge)."""
    f = Path(f)
    if f.name == MERGE:
        return merge_rows(f, name)
    src = "backfill" if (f.parent / META).exists() else "builder"
    return [(name, r["pid"], r["samples"], " | ".join(dict.fromkeys(r["reasons"])), src) for r in read(f.parent) or []]


def merge_rows(f: str | Path, name: str) -> list[tuple]:
    """(NAME, pid, 0, reason, "merge") of every tablet merge.json F leaves out ("left_out": {reason: {"pids": [...]}}),
    sorted by pid; a "left_out" not of that shape stops (TabletDropsError)."""
    lo = json.loads(Path(f).read_text(encoding="utf-8")).get("left_out")
    if not isinstance(lo, dict) or not all(isinstance(v, dict) and isinstance(v.get("pids"), list) for v in lo.values()):
        raise TabletDropsError(f"{f}: no \"left_out\" {{reason: {{\"pids\": [...]}}}} (merge_ur3_sources.py)")
    return sorted(((name, p, 0, why, "merge") for why, v in lo.items() for p in v["pids"]), key=lambda r: (r[1], r[3]))
