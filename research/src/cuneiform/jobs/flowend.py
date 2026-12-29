"""The end of a hand-written flow (the column detector, coldetjob.py; a chosen model's test reads, testread.py; the
training-face read, faceread.py): its verdict file and its exit code by mode, written once for all."""
from __future__ import annotations

import subprocess
import time
from typing import TYPE_CHECKING

from .. import ondisk as OD
from .context import Stop

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from .context import Ctx


def finish(ctx: Ctx, card: str, path: str, out: dict[str, Any]) -> dict[str, Any]:
    """Print OUT["line"]; in a run also write logs/<job>.verdict.json (OUT with the card, job, spec, time, commit).
    OUT without its "verdict" (LibraryVerdict requires it) stops in every mode, so a rehearsal finds it before a run
    fails at its end (the sealed release read's flow lacked it until 2026-12-05)."""
    if "verdict" not in out:
        raise ValueError(f"{card}: the flow's result has no 'verdict' (cuneiform.ondisk.LibraryVerdict requires it)")
    if ctx.mode != "run":
        ctx.say(out["line"])
        return out
    ctx.head("verdict")
    ctx.say(out["line"])
    out.update({"card": card, "job": ctx.job, "spec": path, "written": time.strftime("%Y-%m-%d %H:%M:%S")})
    return write_verdict(ctx, out)


def write_verdict(ctx: Ctx, out: dict[str, Any]) -> dict[str, Any]:
    """OUT with the checkout's commit, written to logs/<job>.verdict.json (cuneiform.ondisk.LibraryVerdict)."""
    try:
        out["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ctx.root, capture_output=True, text=True,
                                       check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        out["commit"] = None
    f = ctx.root / "logs" / f"{ctx.job}.verdict.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    OD.LibraryVerdict.write(f, out)
    ctx.say(f"verdict written: logs/{f.name} (the job edits no tracked file)")
    return out


def preflight_report(ctx: Ctx) -> int:
    """The end of a --preflight (the flow reached its first GPU step): the checks that would stop the job."""
    ctx.head("preflight report")
    ctx.say(f"{len(ctx.stops)} check(s) would stop the job" + (":" if ctx.stops else ""))
    for s in ctx.stops:
        ctx.say(f"  - {s}")
    ctx.say("PREFLIGHT OK: every check passed; the job would go on to the GPU" if not ctx.stops else
            "PREFLIGHT: the job would stop")
    return int(bool(ctx.stops))


def main_run(run: Callable[[], dict[str, Any] | None], ctx: Ctx) -> int:
    """RUN the flow; a Stop ends it (exit 1); a rehearsal ends with its report, a plan with its commands; a run that
    returns a result prints JOB_DONE (exit 0)."""
    from .job import rehearse_report
    try:
        out = run()
    except Stop as e:
        ctx.say(f"STOP: {e}")
        return 1
    if ctx.mode == "rehearse":
        return rehearse_report(ctx)
    if ctx.mode == "plan":
        for c in ctx.cmds:
            ctx.say(f"PLAN {c.key()}")
        ctx.say(f"PLAN: {len(ctx.cmds)} commands")
        return int(bool(ctx.stops))
    if out is None:
        return 1
    ctx.say("JOB_DONE")
    return 0
