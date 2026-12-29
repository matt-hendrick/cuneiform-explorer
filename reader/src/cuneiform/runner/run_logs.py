"""Each GPU-runner run's own log (IDEAS I-444).

The runner (scripts/docs/runner.py task) writes a job's output to logs/<name>.log, one run at a time. Before a new
attempt of the job writes it, keep_earlier moves the earlier attempt's log to logs/runner_runs/<run>.log (run_log),
so the reads an earlier attempt made stay auditable: I-428 ran three attempts into one log, and the attempt that made
all 11 reads lost its log to the resumed one. Until 2026-12-03 the file was overwritten, so an earlier run of a job
with a later one has no log of its own (run_logs: None). Stdlib only, as workqueue."""
from __future__ import annotations

import time
from pathlib import Path

from cuneiform.notebook import work_queue as WQ


def run_log(run: str) -> str:
    """Where the log of runner run RUN is kept once a later attempt of its job started."""
    return f"{WQ.RUNS_DIR}/{run}.log"


def _not_launched(records: list) -> set[str]:
    """The runs whose job never started (their end record says WQ.NOT_LAUNCHED): they opened no log."""
    return {r["run"] for r in records
            if r.get("event") == "end" and str(r.get("how") or "").startswith(WQ.NOT_LAUNCHED)}


def log_writer(name: str, records: list) -> dict | None:
    """The start record of the run that wrote logs/<name>.log last: the last run of job NAME the runner started that
    reached its launch; None when there is none."""
    failed = _not_launched(records)
    starts = [r for r in records if r.get("event") == "start" and r.get("name") == name and r["run"] not in failed]
    return starts[-1] if starts else None


def run_logs(root: Path, records: list) -> dict[str, str | None]:
    """{run: its log} for every run the runner started: logs/runner_runs/<run>.log when a later attempt of its job
    kept it there; logs/<name>.log (its start record's "log") for the run that wrote it last (log_writer); None for a
    run that never launched, or whose log a later attempt overwrote (before 2026-12-03)."""
    root, failed = Path(root), _not_launched(records)
    writers = {r["name"]: r["run"] for r in records if r.get("event") == "start" and r["run"] not in failed}
    return {r["run"]: (run_log(r["run"]) if (root / run_log(r["run"])).is_file() else
                       r.get("log") if writers.get(r["name"]) == r["run"] else None)
            for r in records if r.get("event") == "start"}


def keep_earlier(root: Path, name: str, records: list) -> dict[str, str]:
    """Before a run of job NAME writes logs/<name>.log: the log there, an earlier attempt's, moves to
    logs/runner_runs/<run>.log, RUN the runner run that wrote it (log_writer, when it started before the log's last
    write); a log no runner run can have written (a hand launch, or one older than the runner's records) to
    logs/runner_runs/<name>.<its last write, YYYYmmdd-HHMMSS>.log. An existing file there is never replaced (a .<k>
    suffix is added). Returns {"earlier_log": where it went, repo-relative} for the new run's start record, {} when
    there was no log."""
    root = Path(root)
    log = root / "logs" / f"{name}.log"
    if not log.is_file():
        return {}
    mt = log.stat().st_mtime
    w = log_writer(name, records)
    stem = (w["run"] if w is not None and w["ts"] <= mt + 1
            else f"{name}.{time.strftime('%Y%m%d-%H%M%S', time.localtime(mt))}")
    dest, k = root / WQ.RUNS_DIR / f"{stem}.log", 1
    while dest.exists():
        dest, k = root / WQ.RUNS_DIR / f"{stem}.{k}.log", k + 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.replace(dest)
    return {"earlier_log": dest.relative_to(root).as_posix()}
