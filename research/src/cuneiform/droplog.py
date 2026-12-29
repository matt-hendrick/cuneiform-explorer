"""The record of every item a data script leaves out (IDEAS I-412, rule 4): a JSON-lines sidecar beside the script's
output, one row per item left out, {"id", "reason"} (and the script's own fields: "group" for a pool kept per period or
source, "surface" for a part of an item), sorted by group, id and reason.

The face builders record theirs in <face set>/tablet_drops.jsonl (cuneiform.tabletdrops, IDEAS I-402); this is the
same rule for the collectors, pools and prepare scripts, which before I-412 counted what they left out by reason (a
pool file's "left_out") or printed it, without saying which items (I-402's survey: collect_train_mb3,
collect_ebl_cdliphoto, na_sets, na_train, mb_round, ebl_photos, nb_prepare, ob_genres_prepare, pseudo_texts,
harvest_detr_lines), or classed a failed request as an absent file (collect_ob_lineart).

DropLog is a Counter of the reasons, so the summaries a script wrote before (dict(why.most_common())) are written as
they were, byte for byte; add() also keeps the item. Where the sidecar lives: beside(OUTPUT) for an output file
(<stem>.left_out.jsonl), <dir>/FILE for an output directory."""
from __future__ import annotations

import json
import threading
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform.paths import job_output as JO

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from typing import Any

FILE = "left_out.jsonl"


class DropLogError(ValueError):
    """A drop without an id or a reason (rule 4)."""


def beside(output: str | Path) -> Path:
    """The sidecar of the output file OUTPUT: <dir>/<stem>.left_out.jsonl (mb3_pool.json -> mb3_pool.left_out.jsonl)."""
    p = Path(output)
    return p.with_name(f"{p.stem}.{FILE}")


class DropLog(Counter):
    """Counts by reason (a Counter) and the rows of the items left out (thread-safe add)."""

    def __init__(self, *a: Mapping[str, int] | Iterable[str], **k: int) -> None:
        super().__init__(*a, **k)
        self.rows: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def add(self, item: str, reason: str, *, counted: bool = True, **extra: object) -> None:
        """ITEM left out for REASON, counted under REASON; EXTRA: the script's own fields of the row. counted=False: a
        row the script's summary never counted as a reason (a funnel stage, counted by its survivors: through()),
        marked "funnel": true."""
        if not item or not reason:
            raise DropLogError(f"a drop needs an id and a reason: {item!r}, {reason!r}")
        with self._lock:
            if counted:
                self[reason] += 1
            self.rows.append({"id": item, "reason": reason, **extra, **({} if counted else {"funnel": True})})

    def add_many(self, items: Iterable[str], reason: str, **extra: object) -> None:
        """Each of ITEMS left out for REASON, counted at once: REASON is counted even for no item, as a script's
        `why[reason] += len(items)` did (a Counter holds the key, so the summary's order of ties is as before)."""
        items = list(items)
        if not reason or not all(items):
            raise DropLogError(f"a drop needs an id and a reason: {items[:3]!r}, {reason!r}")
        with self._lock:
            self[reason] += len(items)
            self.rows += [{"id": i, "reason": reason, **extra} for i in items]

    def saved(self, path: str | Path) -> dict[str, int]:
        """Write the rows to PATH (write_rows) and return the counts by reason, most common first: the summary a
        script wrote before I-412, now with the list of its items beside it."""
        write_rows(path, self.rows)
        return dict(self.most_common())


def through(counts: Counter[str], left: DropLog, item: str, stages: Iterable[tuple[str, bool, str]]) -> bool:
    """Pass ITEM through the funnel STAGES ((count name, passed, reason when not), ...) in order: each stage passed is
    counted in COUNTS under its name; at the first one failed, ITEM is recorded in LEFT with its reason, uncounted (the
    funnel counts a stage by its survivors), and False is returned."""
    for name, passed, why in stages:
        if not passed:
            left.add(item, why, counted=False)
            return False
        counts[name] += 1
    return True


def saved_groups(path: str | Path, logs: dict[str, DropLog]) -> dict[str, dict[str, int]]:
    """Write the rows of every log in LOGS ({group: DropLog}, e.g. per period) to PATH, each with its "group", and
    return {group: counts by reason, most common first}."""
    write_rows(path, [{**r, "group": g} for g, log in logs.items() for r in log.rows])
    return {g: dict(log.most_common()) for g, log in logs.items()}


def write_rows(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """PATH (written whole, then renamed): ROWS sorted by group, id and reason. An empty list is an empty file: the
    script left nothing out. Inside a GPU job: refused in its worktree outside data/ runs/ logs/ (I-488)."""
    f = JO.guard_output(path)
    f.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (str(r.get("group", "")), r["id"], r["reason"]))
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    tmp.replace(f)
    return f

