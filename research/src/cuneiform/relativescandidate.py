"""A candidate frozen_relatives file (I-541): a proposed version, not in force, that one build reads by naming it
(build_signlm.py --relatives-candidate FILE). register() makes it readable under its own "version" in the calling
process only (sealedsets.CANDIDATES); the version in force, sealedsets.stamped() and every other process are unchanged,
so no read guard accepts an artifact stamped with it until the version is adopted into sealedsets.RELATIVES."""
from __future__ import annotations

import json
from pathlib import Path

from cuneiform import sealedsets as SS

KEYS = ("version", "same_object", "near_verbatim", "flagged", "eval_relatives")   # v5's layout


def register(path: str | Path) -> str:
    """Register the candidate at PATH (with <stem>_pool.txt beside it, the pool it measured) and return its version.
    Stops (ValueError) on a file lacking KEYS, a version that is empty or names an adopted one (a candidate never
    shadows a version in force), or another file already registered under the version; a missing file or pool stops
    (FileNotFoundError)."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"{p}: no candidate relatives file")
    d = json.loads(p.read_text(encoding="utf-8"))
    miss = [k for k in KEYS if k not in d]
    if miss:
        raise ValueError(f"{p.name}: a candidate relatives file needs {miss}")
    v = d["version"]
    if not isinstance(v, str) or not v or v in SS.RELATIVES:
        raise ValueError(f"{p.name}: candidate version {v!r} is empty or names an adopted version ({sorted(SS.RELATIVES)})")
    pool = p.with_name(f"{p.stem}_pool.txt")
    if not pool.is_file():
        raise FileNotFoundError(f"{pool}: the pool candidate {v} measured is missing")
    if SS.CANDIDATES.get(v, (p,))[0] != p:
        raise ValueError(f"candidate {v} is already registered from {SS.CANDIDATES[v][0]}, not {p}")
    SS.CANDIDATES[v] = (p, pool)
    return v
