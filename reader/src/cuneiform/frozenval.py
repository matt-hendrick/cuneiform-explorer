"""The frozen val sets train_face.py holds out (its FROZEN_VAL: OB val, Ur III val) and the checks that no tablet of
theirs trains or is read by a lineage that trained on it (IDEAS I-447).

train_face's val_split holds out exactly a frozen val set whenever the data holds any of its tablets, but only the
tablets of the first data dir (DATA_DIR, a period's first dir under PERIODS). Until I-447 a frozen val tablet that is a
training exclusion (P100998, an Ur III test2 near-twin) was excused when it was missing from DATA_DIR even if a later
dir held it, and then trained. split_later stops on that (split_missing keeps the rest of the old rule); training_check is the final check over the training rows
after every exclusion; read_problem is the read guard's check of a val read (evalsets.lineage_problem)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from cuneiform.errors import MissingInputError
from cuneiform.paths import repo_files as BF

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path
    from typing import Any


def pids(files: Iterable[str], root: Path) -> set[str]:
    """Every tablet of the frozen val lists FILES (benchmark/ stable names) under ROOT."""
    return set[str]().union(*(set(BF.benchmark_path(f, root, must_exist=False).read_text(encoding="utf-8").split()) for f in files))


def split_later(name: str, frozen: set[str], have: set[str], first: set[str], data_dir: str | Path) -> None:
    """Stop when a tablet of the frozen val set NAME (its tablets FROZEN) is in the data (HAVE) but not in DATA_DIR
    (FIRST): only DATA_DIR's tablets are held out, so it would train (IDEAS I-447)."""
    later = (frozen & have) - first
    if later:
        sys.exit(f"{len(later)} tablets of {name} are in the data but not in {data_dir} (e.g. {sorted(later)[:3]}): "
                 "they would train (the frozen val split is held out of DATA_DIR only); leave them out of every "
                 "later dir (IDEAS I-447)")


def split_missing(name: str, frozen: set[str], have: set[str], data_dir: str | Path,
                  exclusions: Callable[[], set[str]]) -> None:
    """Stop when a tablet of the frozen val set NAME is in no data dir (not in HAVE) and is not a training exclusion
    (EXCLUSIONS: evalsets.training_exclusions): the split could not be held out. A training exclusion is excused (it
    cannot train either: it is only not scored; printed, e.g. P100998 of Ur III val, a test2 near-twin)."""
    missing = frozen - have
    excl = missing & exclusions() if missing else set()
    if excl:
        print(f"{len(excl)} tablets of {name} are training exclusions and not in {data_dir} "
              f"({sorted(excl)[:3]}): val SER is computed without them", flush=True)
    if missing - excl:
        raise MissingInputError(reason=f"{len(missing - excl)} tablets of {name} are not in {data_dir} (e.g. "
                                       f"{sorted(missing - excl)[:3]}): the frozen val split cannot be held out; "
                                       "rebuild the data or leave those tablets out of every data dir",
                                path=str(data_dir), ids=tuple(sorted(missing - excl)))


def trained(tr: list[dict[str, Any]], files: Iterable[str], root: Path) -> set[str]:
    """The tablets of the frozen val lists FILES among the training rows TR."""
    return {r["pid"] for r in tr} & pids(files, root)


def training_check(tr: list[dict[str, Any]], files: Iterable[str], root: Path, production: bool) -> int:
    """The final check (after the split, VAL_FROM, EXCLUDE_FACES and TRAIN_FRAC): how many frozen val tablets train
    (meta.json "frozen_val_trained"); a held-out run stops on any, a production reader (IDEAS I-212) trains on them."""
    hit = trained(tr, files, root)
    if hit and not production:
        sys.exit(f"{len(hit)} tablets of the frozen val sets {tuple(files)} would train (e.g. {sorted(hit)[:3]}): a "
                 "frozen val tablet is held out of every held-out run (train_face val_split); rebuild the data")
    return len(hit)


def line_models(lineage: dict[str, Any], models: Path) -> set[str]:
    """The CRNN line models (train_recog.py) of a lineage record (evalsets.model_lineage): a record of kind "crnn"
    (the backfill's) or a model whose dir under MODELS holds crnn.pt."""
    out: set[str] = set()

    def walk(lin: dict[str, Any]) -> None:
        name = lin.get("model", "?")
        if lin.get("kind") == "crnn" or (models / name / "crnn.pt").is_file():
            out.add(name)
        for a in lin.get("ancestors") or []:
            walk(a)

    walk(lineage)
    return out


def read_problem(name: str, fv: set[str], hits: Callable[[set[str]], dict[str, Any]], lineage: Callable[[], dict[str, Any]],
                 models: Path) -> str | None:
    """Why model NAME may not read the OB val / Ur III val tablets FV, or None (none read: None): a face model of its
    lineage (LINEAGE: evalsets.model_lineage; models under MODELS) trained on one (a direct hit: HITS, evalsets.
    lineage_hits on FV). The
    CRNN line models (line_models) are left out: their trainer never held the frozen vals out, and their exposure is
    known and recorded (FINDINGS F-0063 (h): lines_v2..v5 hold ~210 Ur III val tablets, in the chain of every model
    warm-started from ur3-crnn-05b; the ob-crnn models 21 OB val tablets), so it would stop every Ur III val read."""
    if not fv:
        return None
    crnn = line_models(lineage(), models)
    d = {k: v for k, v in hits(fv)["direct"].items() if k.split(":", 1)[0] not in crnn}
    if not d:
        return None
    return (f"{name} cannot read the frozen val tablets cleanly: its lineage trained on "
            + "; ".join(f"{k} {len(v)} (e.g. {sorted(v)[:3]})" for k, v in sorted(d.items()))
            + " (train_face holds them out by its split; IDEAS I-447)")
