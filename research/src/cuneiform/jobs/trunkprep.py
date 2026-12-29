"""A trunk job's prepare commands and the reads a rule may measure itself (IDEAS I-554). Kept apart from trunk.py (its
size).

  Prepare      Trunk.prepare: a command the job runs at its first GPU step, before any training (I-554: the forced
               alignment an arm trains on). Run when its one output file is missing; a file already there is kept (the
               command's reader checks what it holds: train_face's LINE_CUT its model and targets); after it the file
               must exist. A rehearsal and a plan list the command.
  Reads        Outcomes.reads: the job's reads for a rule that measures them itself (I-554: the line-end excess from
               each read's strata): the run per (tag, model), each run's wrong-tablet control, the tablets the
               comparisons left out per tag (ctl_trained), the checkout's runs root and its run_dir."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from .context import Ctx
    from .trunk import Trunk


@dataclass(frozen=True)
class Prepare:
    """ARGV (uv run python ARGV, cwd the checkout), OUT the one file it writes (under the checkout), WHY."""
    why: str
    argv: tuple[str, ...]
    out: str


def terms(tj: Trunk) -> list[str]:
    """trunk.validate's finding on Trunk.prepare: each a command, a reason and its own file."""
    outs = [p.out for p in tj.prepare]
    if len(set(outs)) != len(outs) or any(not p.argv or not p.why.strip() or not p.out.strip() for p in tj.prepare):
        return [f"prepare: each a command, a reason and its own file ({outs})"]
    return []


def run(ctx: Ctx, tj: Trunk) -> None:
    """Trunk.prepare, in order: each command run when its file is missing (a rehearsal lists it, as every writer)."""
    for p in tj.prepare:
        ctx.head(f"prepare: {p.why}")
        if ctx.mode == "run" and ctx.path(p.out).is_file():
            ctx.say(f"{p.out} exists: kept (its reader checks it)")
            continue
        ctx.run(list(p.argv), writes=p.out, what=p.why)
        if ctx.mode == "run":
            ctx.check(ctx.path(p.out).is_file(), f"{p.out} missing after: {p.why}")


@dataclass(frozen=True)
class Reads:
    """The run whose numbers are used per (tag, model) (a stand-in when rehearsing), each run's wrong-tablet control
    (matched F1, mismatched F1), per tag whose comparisons left out ctl_trained the file of those tablets (None: the
    list is empty), the checkout's runs root and its run_dir (a run's folder by name). left_out of a tag no comparison
    excluded from is empty."""
    runs: dict[tuple[str, str], str]
    wrong: dict[str, Any]
    excluded: dict[str, str | None]
    runs_dir: Path
    run_dir: Callable[[str], Path]

    def run(self, tag: str, model: str) -> str:
        if (tag, model) not in self.runs:
            raise KeyError(f"no read of {tag} by {model} in this job")
        return self.runs[(tag, model)]

    def left_out(self, tag: str) -> set[str]:
        f = self.excluded.get(tag)
        return set(Path(f).read_text(encoding="utf-8").split()) if f is not None else set()


def reads(ctx: Ctx, st: Any) -> Reads:
    """The job state's reads (trunk._State: runs, wrong, ctl_trained as the pairs took them)."""
    return Reads(dict(st.runs), dict(st.wrong), {t: (str(ctx.path(f)) if f else None) for t, f in st.ctl_trained.items()},
                 ctx.runs(), ctx.run_dir)
