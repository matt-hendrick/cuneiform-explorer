"""The local viewer's view of backlog drafts (IDEAS I-705): which runs are drafts, and what a read left empty."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from cuneiform import ondisk as OD
from cuneiform import unread as UR

if TYPE_CHECKING:
    from pathlib import Path


def run_role(d: Path) -> str | None:
    """The run's role in runs/README.md (its about.json, cuneiform.ondisk.RunAbout: "drafts" for the backlog reads,
    jobs.backlogread), which puts it in the picker's drafts group; None without one. Looked at on each listing, like
    words.json, so a role written after the scan shows."""
    f = d / OD.RunAbout.NAME
    if not f.is_file():
        return None
    try:
        return OD.RunAbout.read(f).role or None
    except (OSError, ValueError) as e:     # listed by its set, and said in the server window (never silently)
        print(f"viewer: {f} unreadable ({e}): {d.name} is listed by its set, not as drafts", file=sys.stderr)
        return None


def rows_empty(pred_raw: dict[str, Any]) -> dict[str, int] | None:
    """The rows the reader found and decoded to nothing (cuneiform.unread's record), counted by surface: {surface: n},
    {} when the read recorded none, None when the read predates the record (so it cannot tell "not read" from "no
    text"). The page says which, so an empty draft is never shown as a blank tablet."""
    rec = pred_raw.get(UR.KEY)
    if rec is None:
        return None
    return {s: sum(len(v) for v in cols.values()) for s, cols in (rec.get("rows_empty") or {}).items()
            if any(cols.values())}
