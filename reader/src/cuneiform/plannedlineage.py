"""A planned lineage backfill entry (data/models/lineage_backfill.json "planned": written from a job script before its
model trained) checked against the run's meta.json n_train: evalsets.model_lineage trusts such an entry only when this
reproduces it. Kept apart from evalsets.py, whose size the strict checks hold (IDEAS I-445)."""
from __future__ import annotations

import json

from . import facefilter as FL
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# What train_face.py drops from training beyond its size filter and its held-out tablets (val_pids, sel_pids): a planned
# backfill entry for a run that set any of them is refused, never reproduced (IDEAS I-445). Reproducing them would be a
# second copy of train_face's row choice here, and evalsets cannot import the one copy (batch_memory.training_rows:
# it needs torch and train_face.py). Only a model trained before 2026-11-26 reaches the check (train_face records the
# lineage in meta.json since), and such a model's meta.json records no recipe env: then the n_train count is the only
# evidence, and a run that dropped rows counts fewer than its dirs give, so it fails closed there too.
NOT_REPRODUCED = ("EXCLUDE_PIDS", "EXCLUDE_FACES", "TRAIN_FRAC")


def row_drops(entry: dict, meta: dict) -> list[str]:
    """The NOT_REPRODUCED settings a planned entry or its run's meta.json "recipe" env names."""
    env = (meta.get("recipe") or {}).get("env") or {}
    out = [k for k in ("EXCLUDE_PIDS", "EXCLUDE_FACES") if env.get(k)]
    if entry.get("exclude_pids") and "EXCLUDE_PIDS" not in out:
        out.insert(0, "EXCLUDE_PIDS")
    frac = env.get("TRAIN_FRAC")
    if frac not in (None, "") and float(frac) < 1:
        out.append("TRAIN_FRAC")
    return out


def reproduced_n_train(entry: dict, meta: dict, resolve: Callable[[str], Path]) -> bool | str:
    """True when the entry's data dirs, filtered as train_face.py filters rows (cuneiform.facefilter: h, w >= 32, <= 400 target tokens; a long row
    gives its bands under the FACE_BANDS meta.json records) and
    less meta's val/selection tablets, give meta's n_train; otherwise a short reason. A run with EXCLUDE_PIDS,
    EXCLUDE_FACES or TRAIN_FRAC (NOT_REPRODUCED) is refused with that reason, never counted."""
    drops = row_drops(entry, meta)
    if drops:
        return (f"its run set {', '.join(drops)}, which this check does not reproduce (train_face's row choice is "
                "batch_memory.training_rows; plannedlineage.NOT_REPRODUCED)")
    held = set(meta.get("val_pids") or []) | set(meta.get("sel_pids") or [])
    n = 0
    bands = FL.bands_of(meta)
    for d in entry.get("data") or []:
        f = resolve(d["dir"]) / "index.jsonl" if isinstance(d, dict) else None
        if f is None or not f.exists():
            return f"data {d} missing"
        with open(f, encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                n += FL.n_rows(r, bands) if r["pid"] not in held else 0
    return True if n == meta.get("n_train") else (f"{n} rows against n_train {meta.get('n_train')}; a run with "
                                                  f"{', '.join(NOT_REPRODUCED)} unrecorded counts fewer")
