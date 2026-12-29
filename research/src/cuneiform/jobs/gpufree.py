"""The GPU-alone check of a flow that must not run beside a trainer or a read (the self-training pool's
detector pass, detectpass.py; once the detector backend's parity, df9c0b00b4:src/cuneiform/jobs/detrparity.py): no python process on the GPU by
`nvidia-smi --query-compute-apps`. The runner (pueue's gpu group) runs one GPU job at a time; this check catches a
trainer or read started by hand. The job never waits: a busy GPU stops it (rule 4). Run mode only: a rehearsal or a
plan runs while the GPU is busy."""
from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .context import Ctx


def check(ctx: Ctx) -> None:
    """No python process on the GPU (run mode; nvidia-smi missing or failing stops)."""
    if not ctx.live:
        ctx.say("  (checked by the run: a rehearsal or plan runs while the GPU is busy)")
        return
    exe = shutil.which("nvidia-smi")
    if not ctx.check(exe is not None, "nvidia-smi not found") or exe is None:
        return
    r = subprocess.run([exe, "--query-compute-apps=process_name", "--format=csv,noheader"], capture_output=True,
                       text=True, check=False)
    ctx.check(r.returncode == 0, f"nvidia-smi exited {r.returncode}: {(r.stderr or r.stdout).strip()[:200]}")
    apps = [ln for ln in r.stdout.splitlines() if "python" in ln.lower()]
    ctx.check(not apps, f"a python process holds the GPU ({len(apps)}): not running beside it")
    ctx.say(f"  compute apps ({len(r.stdout.splitlines())}): {r.stdout.strip()}")
