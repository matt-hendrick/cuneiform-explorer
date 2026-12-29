"""The stamp of a run's per-tablet score cache (predstore.SCORES): what its scores were scored under (the gold parse,
gold revision, gold set and per-tablet numbers), written with the cache in the Parquet file's key-value metadata by
runs.score_run through predstore.write_scores, and compared with its summary.json's by scorecache (IDEAS I-524: a cache
scored under something else than its summary is stale)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import predstore as PS


def stamp_key(level: str) -> str:
    """The key of LEVEL's stamp in the score cache's Parquet metadata (predstore.write_scores writes it)."""
    return f"scored_{level}"


def read_score_stamp(d: Path, level: str) -> str | None:
    """The stamp predstore.write_scores recorded with D's LEVEL scores (score_stamp: what they were scored under), None
    when there is none (no table, the old per-tablet files, or a table written before 2026-12-06)."""
    f = Path(d) / PS.SCORES
    if not f.is_file():
        return None
    import duckdb
    con = duckdb.connect()
    try:
        r = con.execute("SELECT decode(value) FROM parquet_kv_metadata(?) WHERE decode(key) = ?",
                        [str(f), stamp_key(level)]).fetchone()
    finally:
        con.close()
    return None if r is None else str(r[0])


def score_stamp(gold_parse: str, gold_revision: str, gold_set: str | None, per_tablet: dict[str, dict[str, Any]]) -> str:
    """What a level's per-tablet score cache was scored under: a hash of the gold parse, the gold revision, the gold
    set and the per-tablet numbers the summary holds for them (runs.score_run writes it with the cache,
    read_score_stamp reads it). A cache whose stamp differs from its summary's (summary_stamp) is stale: the summary
    was re-scored (a new gold parse, revision or scorer) and the cache was not, or the other way round (IDEAS I-524)."""
    key = {"gold_parse": gold_parse, "gold_revision": gold_revision, "gold_set": gold_set, "per_tablet": per_tablet}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
