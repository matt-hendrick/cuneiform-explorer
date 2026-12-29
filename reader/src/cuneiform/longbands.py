"""Long bands (IDEAS I-261, I-338): how a model's face data dirs were built, from the provenance file
benchmark/long_bands_provenance_v0.json and each dir's drops.json; cuneiform.recipe reads them as the
long_bands behaviour of a model and re-exports these names."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from cuneiform.paths import repo_files as _BF

if TYPE_CHECKING:
    from collections.abc import Collection
from . import ondisk_files as ODF
from .recipefile import ROOT, UNKNOWN, training_dir

# ---- long bands: how a model's data dirs were built ------------------------------------------------------------------
LONG_BANDS_FILE = PurePosixPath("benchmark/long_bands_provenance_v0.json")   # stable name (benchmark/reports)
_SHA1 = re.compile(r"[0-9a-f]{40}")
LONG_BANDS_LEGACY = "v1"    # what drops.json "long_bands": true (I-261, before the I-338 stamp) means: the band rule of
#                             1db1870442, v1 (a later version is stamped, never inferred from the boolean)
LONG_BANDS_VERSIONS = ("v1",)   # every version of the behaviour ever declared (a provenance entry may name any; the
#                                 check compares it with the version that runs today)


def long_bands_provenance(root: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """{data dir: entry} of benchmark/long_bands_provenance_v0.json: what a face set built before drops.json recorded
    "long_bands" (I-261, 2026-11-28) was built with, established from its build's evidence (IDEAS I-321's stop,
    2026-12-01). An entry: long_bands (a version of the behaviour, or "off": long faces dropped), index_sha1 (the
    dir's index.jsonl as checked: a rebuilt or edited dir no longer matches, and is unknown again), evidence (one or
    more statements), checked (YYYY-MM-DD). A missing file or a malformed entry stops (ValueError)."""
    from cuneiform.settings import feature_flags as FF
    p = _BF.benchmark_path(LONG_BANDS_FILE, root or ROOT)
    dirs = json.loads(p.read_text(encoding="utf-8")).get("dirs")
    if not isinstance(dirs, dict) or not dirs:
        raise ValueError(f"{p}: no \"dirs\"")
    ok = {*LONG_BANDS_VERSIONS, FF.BEHAVIOURS["long_bands"].version, FF.OFF}
    bad = []
    for d, e in dirs.items():
        if not str(d).startswith("data/") or "\\" in str(d):
            bad.append(f"{d}: not a data/<dir> path")
        if e.get("long_bands") not in ok:
            bad.append(f"{d}: long_bands {e.get('long_bands')!r}, not one of {sorted(ok)}")
        if not _SHA1.fullmatch(str(e.get("index_sha1") or "")):
            bad.append(f"{d}: index_sha1 {e.get('index_sha1')!r}")
        ev = e.get("evidence")
        if not isinstance(ev, list) or not ev or not all(isinstance(x, str) and x.strip() for x in ev):
            bad.append(f"{d}: no evidence")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(e.get("checked") or "")):
            bad.append(f"{d}: checked {e.get('checked')!r}")
    if bad:
        raise ValueError(f"{p}: malformed:\n  " + "\n  ".join(bad))
    return dirs


def _drops_long_bands(drops: dict[str, Any]) -> Any:
    """The long-bands version a drops.json records: its "pipeline" stamp (I-338), else its "long_bands" field (I-261:
    true = the band path, false = the drop path); None when it records neither. A value it cannot read is UNKNOWN."""
    from cuneiform.settings import feature_flags as FF
    pipe = drops.get("pipeline")
    beh = pipe.get("behaviour") if isinstance(pipe, dict) else None
    if pipe is not None and not isinstance(beh, dict):
        return UNKNOWN                                       # a pipeline block without its behaviour map
    st = beh.get("long_bands") if beh is not None else None
    if st is not None:
        return st if st in (*LONG_BANDS_VERSIONS, FF.BEHAVIOURS["long_bands"].version, FF.OFF) else UNKNOWN
    lb = drops.get("long_bands")
    if lb is None:
        return None
    if lb is True or lb == 1 or str(lb).lower() in ("1", "true"):
        return LONG_BANDS_LEGACY                             # the band path, v1's rule since 2026-11-25 (I-096)
    if lb is False or lb == 0 or str(lb).lower() in ("0", "false"):
        return FF.OFF
    return UNKNOWN


def long_bands_of_dir(d: str, data_root: Path, root: Path | str | None = None) -> tuple[Any, str]:
    """(version | "off" | UNKNOWN, how) of data dir D (data/<name>) under DATA_ROOT: its drops.json's record, else the
    provenance file's entry for it (long_bands_provenance) while its index.jsonl is the one checked; else UNKNOWN, with
    why (no default: rule 4). The file is read only for a dir whose drops.json records nothing (the file's entries are
    such dirs: tests/registry/test_long_bands_provenance.py)."""
    name = str(d).replace("\\", "/")
    key = name if name.startswith(("data/", "logs/")) else f"data/{name}"
    base = training_dir(d, data_root, root)
    f = base / "drops.json"
    got = _drops_long_bands(ODF.FaceSetDrops.read(f).as_dict()) if f.exists() else None
    if got is UNKNOWN:
        return UNKNOWN, f"{d}: drops.json long_bands unreadable"
    if got is not None:
        return got, f"{d}: drops.json"
    prov = long_bands_provenance(root).get(key)
    if prov is None:
        why = "drops.json has no long_bands (built before I-261)" if f.exists() else "no drops.json"
        return UNKNOWN, f"{d}: {why}, and no entry in {LONG_BANDS_FILE}"
    idx = base / "index.jsonl"
    if not idx.exists():
        return UNKNOWN, f"{d}: no index.jsonl (its {LONG_BANDS_FILE} entry cannot be matched)"
    h = hashlib.sha1(idx.read_bytes()).hexdigest()
    if h != prov["index_sha1"]:
        return UNKNOWN, (f"{d}: index.jsonl sha1 {h[:10]}, not the {prov['index_sha1'][:10]} its {LONG_BANDS_FILE} "
                         "entry was checked on (rebuilt or edited since)")
    return prov["long_bands"], f"{d}: {LONG_BANDS_FILE.name} (checked {prov['checked']})"


def long_bands_of_dirs(dirs: Collection[str], data_root: Path | None, root: Path | str | None = None) -> tuple[Any, str]:
    """(version | "off" | UNKNOWN, how) of a model's data dirs: their one value (long_bands_of_dir), UNKNOWN when one
    is unknown, when they differ, or without DATA_ROOT."""
    if data_root is None:
        return UNKNOWN, "data dirs not read (no data root)"
    if not dirs:
        return UNKNOWN, "no data dirs"
    got = [(d, *long_bands_of_dir(d, data_root, root)) for d in dirs]
    unknown = [how for _d, v, how in got if v is UNKNOWN]
    if unknown:
        return UNKNOWN, "; ".join(unknown)
    vals = {v for _d, v, _how in got}
    if len(vals) > 1:
        return UNKNOWN, "data dirs differ: " + "; ".join(f"{d} {v}" for d, v, _how in got)
    srcs = sorted({how.split(": ", 1)[1] for _d, _v, how in got})
    return vals.pop(), "every data dir's " + " / ".join(srcs)
