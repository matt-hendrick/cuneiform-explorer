"""Where a train_face.py run stops before its schedule's end, by two diagnostics that change nothing it trains (neither
is a recipe variable):
STOP_AFTER=k (IDEAS I-207): stop after epoch k, exactly as a kill at that epoch boundary would (parse_stop_after;
  train_face.py keeps state.pt, writes no meta.json).
PROFILE_STEPS=N (IDEAS I-451): the run's first N training steps measured, then OUT_DIR/profile.json and exit 0 with
  nothing saved (Limits). The run is train_face's in every respect (its data, batches, net, optimiser, schedule,
  loader and host syncs) up to the end of step N of its first epoch; an epoch shorter than N steps stops. Per step the
  record holds the wall time since the previous step's end (the first: since the loop began, so the loader's start
  is in it), the faces, the real and the padded grid cells (H/16 x W/4, facectc.FaceCTC.grid: the unit of
  batch_memory.py's predictions) and the training loss (None for a skipped step). The device is synchronised before
  the first and after the last step, so the steps' wall total is exact; the GPU's peak allocated and reserved memory
  over the steps is recorded (None on the CPU). A profile starts in a fresh OUT_DIR only: a state.pt there (a resume)
  stops, since the steps measured would not be the run's first. cuneiform.jobs.profilejob runs the arms and
  summarises the records."""
from __future__ import annotations

import faulthandler
import json
import sys
import time
from typing import TYPE_CHECKING, Any

import torch

from cuneiform.errors import ConfigError, StaleArtifactError
from cuneiform.reader import face_ctc as F

if TYPE_CHECKING:
    from pathlib import Path


def parse_stop_after(v: str | None, epochs: int) -> int | None:
    """STOP_AFTER (IDEAS I-207): unset -> None (off); otherwise an integer in [1, epochs - 1]. Anything else stops."""
    if v is None:
        return None
    try:
        k = int(v)
    except ValueError:
        raise ConfigError(subject=f"STOP_AFTER={v!r}", reason="expected an integer number of epochs",
                          setting="STOP_AFTER") from None
    if not 1 <= k < epochs:
        raise ConfigError(subject=f"STOP_AFTER={v!r}", reason=f"must be between 1 and {epochs - 1} (below the {epochs} "
                                                              "training epochs)", setting="STOP_AFTER")
    return k


def parse_profile_steps(v: str | None) -> int | None:
    """PROFILE_STEPS: unset -> None (off); else a positive integer. Anything else stops."""
    if v is None:
        return None
    try:
        n = int(v)
    except ValueError:
        raise ConfigError(subject=f"PROFILE_STEPS={v!r}", reason="expected a whole number of steps",
                          setting="PROFILE_STEPS") from None
    if n < 1:
        raise ConfigError(subject=f"PROFILE_STEPS={v!r}", reason="must be at least 1", setting="PROFILE_STEPS")
    return n


def cells(x_shape: tuple[int, ...], sizes: list[tuple[int, int]]) -> tuple[int, int]:
    """(real, padded) grid cells of one batch: the faces' own, and the batch tensor's (every face padded to it)."""
    real = sum(h * w for h, w in F.FaceCTC.grid(sizes))
    gh, gw = F.FaceCTC.grid([(int(x_shape[-2]), int(x_shape[-1]))])[0]
    return real, len(sizes) * gh * gw


class Limits:
    """STOP_AFTER and PROFILE_STEPS of one train_face.py run: made from the run's settings, check_resume() once its
    state.pt is read, begin() before the loop, step() after each step, epoch_end() after an epoch's steps, stop_here()
    after the epoch's state.pt is saved. Both unset, every call returns at once: the run is train_face's default."""

    def __init__(self, stop_after: str | None, profile_steps: str | None, epochs: int, out: Path,
                 extra: dict[str, Any]) -> None:
        self.stop_after = parse_stop_after(stop_after, epochs)     # None: off
        self.steps = parse_profile_steps(profile_steps)            # None: off
        self.epochs, self.out, self.extra, self.cuda = epochs, out, extra, False
        self.rows: list[dict[str, Any]] = []
        self.losses: list[torch.Tensor | None] = []
        self.skipped = 0
        self.t0 = self.t = 0.0

    def check_resume(self, start: int) -> None:
        """A resumed run (START epochs done) already at or past STOP_AFTER stops; a profile in a folder holding a
        state.pt stops (its steps would not be the run's first)."""
        if self.stop_after is not None and start >= self.stop_after:
            raise StaleArtifactError(subject=f"STOP_AFTER={self.stop_after}", reason=f"{self.out}/state.pt is already "
                                                                                     f"at epoch {start}; rerun without "
                                                                                     "STOP_AFTER to finish the run",
                                     path=f"{self.out}/state.pt")
        if self.steps is not None and (self.out / "state.pt").exists():
            raise StaleArtifactError(text=f"PROFILE_STEPS={self.steps}: {self.out} holds a state.pt: a profile "
                                          "measures a run's first steps, in a fresh OUT_DIR",
                                     reason="a profile measures a run's first steps, in a fresh OUT_DIR",
                                     path=str(self.out / "state.pt"), exists=True)

    def begin(self, cuda: bool) -> None:
        """Before the first step: a profile synchronises the device and resets its peaks."""
        self.cuda = cuda
        if self.steps is not None:
            if cuda:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            print(f"PROFILE_STEPS={self.steps}: the first {self.steps} steps measured, then OUT_DIR/profile.json and "
                  "exit (nothing saved)", flush=True)
        self.t0 = self.t = time.perf_counter()

    def step(self, x_shape: tuple[int, ...], sizes: list[tuple[int, int]], loss: torch.Tensor, skipped: int,
             nb: int) -> None:
        """Record one step (SKIPPED: the epoch's skipped steps so far; one more than at the last call: this step was
        skipped, its loss not recorded); after the profile's last step, write profile.json and exit 0."""
        if self.steps is None:
            return
        last = len(self.rows) + 1 == self.steps
        if last and self.cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        real, padded = cells(x_shape, sizes)
        self.rows.append({"s": now - self.t, "faces": len(sizes), "real": real, "padded": padded})
        self.losses.append(None if skipped > self.skipped else loss.detach().float())
        self.skipped, self.t = skipped, now
        if last:
            print(self.write(nb), flush=True)
            sys.exit(0)

    def epoch_end(self) -> None:
        """A profile whose first epoch ended before its last step stops (nothing written, nothing saved)."""
        if self.steps is not None:
            raise ConfigError(subject=f"PROFILE_STEPS={self.steps}", reason="the first epoch ended after "
                                                                            f"{len(self.rows)} steps: profile fewer "
                                                                            "steps", setting="PROFILE_STEPS")

    def stop_here(self, epoch: int) -> bool:
        """STOP_AFTER: True after its epoch (its state.pt saved), as a kill at this epoch boundary would."""
        if self.stop_after is None or epoch != self.stop_after:
            return False
        faulthandler.cancel_dump_traceback_later()
        print(f"STOP_AFTER={self.stop_after}: stopped after epoch {epoch} of {self.epochs} (LR schedule of the "
              f"{self.epochs}-epoch run); state.pt kept, no meta.json: rerun without STOP_AFTER to resume", flush=True)
        return True

    def write(self, nb: int) -> str:
        """OUT_DIR/profile.json (the steps, the epoch's batch count NB, the peaks, EXTRA); the line to print."""
        for r, lo in zip(self.rows, self.losses):
            r["loss"] = None if lo is None else float(lo.item())
        rec = {"steps": self.rows, "nb": nb, "wall_s": self.t - self.t0,
               "max_allocated_gb": torch.cuda.max_memory_allocated() / 2**30 if self.cuda else None,
               "max_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if self.cuda else None, **self.extra}
        (self.out / "profile.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        return (f"PROFILE_STEPS={self.steps}: {len(self.rows)} steps in {rec['wall_s']:.1f} s; epoch {nb} batches; "
                f"{self.out / 'profile.json'} written; exiting without saving the model")
