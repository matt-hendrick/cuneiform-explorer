"""What the sets' frozen report-apart pairs pass for a read (IDEAS I-392; cuneiform.setapart): face_infer's config.json
"set_report_apart", information only (no comparison reads it). Kept out of setapart.py, which evalsets imports: this
module imports evalsets."""
from __future__ import annotations

from typing import TYPE_CHECKING

from . import evalsets as E
from . import setapart as SA

if TYPE_CHECKING:
    from typing import Any
    from collections.abc import Iterable
    from pathlib import Path


def config(model_dir: Path | str, tablet_ids: Iterable[str]) -> dict[str, Any]:
    """{"set_report_apart": setapart.record} when the frozen pairs passed near-copy hits of MODEL_DIR's lineage on
    these tablets (the lineage guard read them so), else {}."""
    ids = list(tablet_ids)
    guarded = E.guarded_sets_read(ids)
    if not guarded:
        return {}
    _h, over, lists = E.set_apart_override(E.lineage_hits(model_dir, ids), E.read_ids(ids), guarded)
    rec = SA.record(over, lists)
    return {"set_report_apart": rec} if rec not in (None, {}) else {}
