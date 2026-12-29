"""The one key a job's records match it by (IDEAS I-618): lineage exceptions, predecessors' verdicts, the job a
verdict names. job_id(job) is its spec's stem, or the name itself where that would join two jobs; job_verdict(job)
is the verdict file a predecessor reads."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform.paths.repo_files import JOB_SPECS, JOBS, WRAPPER_JOB, job_name, job_spec_rel, root_of

if TYPE_CHECKING:
    from collections.abc import Callable

    from cuneiform.paths.repo_files import StrPath


def job_id(job: str | Path, root: StrPath | None = None) -> str:
    """The one key a job's records match it by: its spec's stem. A name from before I-525, `<yyyy-mm-dd>_<topic>`, is
    the same job as its spec's stem only when its topic names that spec (dashes as underscores) and it ran that spec
    (job_spec_rel: its wrapper), or, with no wrapper to say, the tree at ROOT holds that spec; otherwise (a bash job, a
    wrapper that ran its spec under another name and models, I-423's aug arm) it is its own key."""
    name = job_name(job)
    if WRAPPER_JOB.fullmatch(f"{JOBS}/{name}.sh") is None:
        return name
    stem = name.split("_", 1)[1].replace("-", "_")
    try:
        ran = Path(job_spec_rel(f"{JOBS}/{name}.sh", root)).stem
    except ValueError as e:
        ran = stem if "no job script of that name" in str(e) and (root_of(root) / JOB_SPECS / f"{stem}.py").is_file() \
            else None
    return stem if ran == stem else name


def job_verdict(job: str, exists: Callable[[str], bool], root: StrPath | None = None) -> str:
    """The verdict of JOB as a predecessor reads it: logs/<name>.verdict.json under the name JOB gives when EXISTS
    says that file is there (an existing record is never replaced by a re-run's), else under its key (job_id: a dated
    name whose job ran under its spec's stem since I-525)."""
    own = f"logs/{job_name(job)}.verdict.json"
    return own if exists(own) else f"logs/{job_id(job, root)}.verdict.json"
