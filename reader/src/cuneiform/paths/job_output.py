"""Where a GPU job may write (IDEAS I-488): the one output rule.

A GPU job runs in a job worktree, `<checkout>/.claude/jobruns/<run>/` (cuneiform.runner.job_worktrees), whose data/, runs/ and
logs/ are links to the main checkout's. A file it writes anywhere else in the worktree (benchmark/, notebook/,
src/, tmp/, ...) is not the checkout's: it is lost when the worktree is removed, or kept there unseen. So inside a job
(CUNEIFORM_JOB_RUN, set by job_worktrees.job_env, names its worktree) the writers of records (ondisk_base.Record.write), drop
logs (droplog, tabletdrops), provenance sidecars and benchmark files (repo_files.benchmark_out) refuse such a path before
anything is written (guard_output); outside a job nothing changes. A rehearsal of a job spec (`python -m
cuneiform.jobs ... --rehearse`) runs under the same rule in the checkout it rehearses in (job_run), so a writer the
job would have refused fails there first. The runner copies back what a job still leaves in its worktree
(runner_files.rescue). Stdlib only; imports nothing else of the package."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

JOB_RUN_ENV = "CUNEIFORM_JOB_RUN"   # set by job_worktrees.job_env: the job worktree a job runs in
SHARED = ("data", "runs", "logs")   # a job worktree's links to the main checkout's directories: where a job may write


class OutputRefused(RuntimeError):
    """A write a job may not make: inside its worktree, outside data/ runs/ logs/ (output_problem)."""


def output_problem(path: str | os.PathLike[str], env: Mapping[str, str] | None = None) -> str | None:
    """Why PATH may not be written now, or None. Only inside a job run (ENV, default os.environ, holds JOB_RUN_ENV):
    a path in the job's worktree outside data/, runs/ and logs/ (the links to the checkout's). The path is taken as
    given (relative to the working directory) and not resolved through links: a path through the worktree's data/ is
    the checkout's file. Outside a job: always None."""
    wt = (os.environ if env is None else env).get(JOB_RUN_ENV)
    if wt is None or wt == "":
        return None
    # absolute and normalised, links NOT resolved: the worktree's data/ is a link the job may write through
    p, w = (os.path.normcase(os.path.normpath(Path(x).absolute())) for x in (path, wt))
    try:
        if os.path.commonpath([p, w]) != w:
            return None
    except ValueError:                  # another drive: not in the worktree
        return None
    parts = Path(os.path.relpath(p, w)).parts           # () for the worktree itself
    if parts and parts[0] in {os.path.normcase(d) for d in SHARED}:
        return None
    return (f"{path}: inside a job a file is written in its worktree ({wt}) only under "
            f"{', '.join(d + '/' for d in SHARED)}; anything else is lost when the worktree is removed "
            f"(IDEAS I-488): write it under runs/ or logs/, or make the file in a CPU step in the main checkout")


def guard_output(path: str | os.PathLike[str]) -> Path:
    """PATH, after output_problem: a write a job may not make raises OutputRefused before anything is written."""
    why = output_problem(path)
    if why is not None:
        raise OutputRefused(why)
    return Path(path)


@contextmanager
def job_run(root: Path) -> Generator[None]:
    """The output rule for ROOT while the block runs (JOB_RUN_ENV set, its children inherit it; restored after):
    a job spec's rehearsal in ROOT refuses what the job would."""
    old = os.environ.get(JOB_RUN_ENV)
    os.environ[JOB_RUN_ENV] = str(Path(root).absolute())
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(JOB_RUN_ENV, None)
        else:
            os.environ[JOB_RUN_ENV] = old
