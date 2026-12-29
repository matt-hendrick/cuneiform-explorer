"""A read made with a provisional checkpoint (IDEAS I-518; an explicit rule-4 exception): `cuneiform setup
--provisional` (cuneiform.portable.checkpoint) installs a finished epoch of a model still training in place of a
release's reader, for information only. Its manifest carries "provisional" (the label, the model, the epoch, the
source); every read with it says so when it starts (banner) and stamps the record in its portable.json (stamp); the
viewer marks it in the run list (label); and the tools that pair, pool or decide on scores refuse it (refused:
cuneiform.scorecache.tablet_scores, cuneiform.ser.read). `cuneiform compare` shows it, marked. This module imports nothing
of the package, so any of them can use it."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from cuneiform.errors import GuardError
from . import ondisk_portable as OP


def of(run_dir: Path) -> dict[str, Any] | None:
    """The provisional checkpoint run RUN_DIR was read with (its portable.json "provisional"), or None."""
    rec = OP.PortableRead.read_if(Path(run_dir) / "portable.json")
    return rec.provisional if rec is not None else None


def describe(p: dict[str, Any]) -> str:
    return f"{p.get('label')}: {p.get('model')} epoch {p.get('epoch')}"


def label(run_dir: Path) -> str | None:
    """"<label>: <model> epoch N" for a provisional read (the viewer's run list marks it), None for any other run."""
    p = of(run_dir)
    return describe(p) if p is not None else None


def refused(run_dir: Path, what: str) -> Path:
    """RUN_DIR, or a stop (SystemExit) when it is a provisional read: WHAT (a compare or decide tool) never takes one."""
    p = of(run_dir)
    if p is not None:
        raise GuardError(reason=f"{Path(run_dir).name} was read with a provisional checkpoint ({describe(p)}): {what} "
                                "refuses it (information only; `cuneiform compare` shows it)", guard="provisional",
                         ids=(Path(run_dir).name,))
    return Path(run_dir)


def banner(manifest: dict[str, Any]) -> str:
    """The line a read with MANIFEST adds to its start: "" for a release, the PROVISIONAL warning otherwise."""
    p = manifest.get("provisional")
    return ("" if p is None else f"\n  PROVISIONAL ({describe(p)}): information only; the compare and decide tools "
            "refuse this run")


def stamp(manifest: dict[str, Any]) -> dict[str, Any]:
    """What a read with MANIFEST adds to its portable.json: {"provisional": ...} or nothing."""
    p = manifest.get("provisional")
    return {} if p is None else {"provisional": p}
