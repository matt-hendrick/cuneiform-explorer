"""The timing record (IDEAS I-526): one append-only file, logs/timings.jsonl of the main checkout, one JSON line per
timed step: {step, kind, start (ISO, local time with its offset), seconds, card (I-NNN or null), commit (HEAD, short)}.

Its writers (kind): the commit hook's steps (commit; .githooks/pre-commit through cuneiform.timed --hook), test
passes (tests: scripts/dev/run_tests.py) and, in the nightly only, each test over TEST_MIN_S (test: this module as a
pytest plugin,
`-p cuneiform.processes.timings`), merge checks (merge: scripts/dev/merge_branch.py, cuneiform-lab dev timed by hand),
GPU jobs and their epochs (gpu: read from the runner's state file and the training logs by cuneiform.timing_report,
nightly), and the project CLIs' commands over CLI_MIN_S (cli: `cli` and time_command). cuneiform.timing_report
reads it nightly, writes the verdict (VERDICT) and trims it; status_line is the verdict's line in workqueue_view.py.

Writing is best-effort, an explicit exception to AGENTS.md rule 4: the record measures the tools, so a write that fails
(no checkout, a locked or read-only file, a full disk) must never stop, slow or change the step it measures; it is
dropped without a word, and a missing day shows as a missing or stale verdict instead. Each line is one os.write on a
file opened for appending; on Windows two processes appending at the same instant can still overlap, and a garbled or
lost line is skipped by `read`. A run under pytest (PYTEST_CURRENT_TEST) never writes the real record unless it names
the file (the nightly's plugin does). The commit and the main checkout are read from git's files (no git process):
~1.5 ms a line."""
from __future__ import annotations

import atexit
import contextlib
import datetime
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

RECORD = "logs/timings.jsonl"
VERDICT = "logs/timings_verdict.json"   # cuneiform.timing_report's nightly verdict
STALE_H = 36                            # a verdict older than this: the nightly did not run
CLI_MIN_S = 1.0                         # a CLI command is recorded when it took longer
TEST_MIN_S = 1.0                        # a test (setup, call and teardown) is recorded when it took longer
PLUGIN_ENV = "CUNEIFORM_TEST_TIMINGS"   # set by the nightly: the plugin records each test over TEST_MIN_S
CARD_RE = re.compile(r"(?<![A-Za-z0-9])[Ii]-?(\d{3})(?!\d)")
# the checkout this code lives in: the folder above src/ (not from __name__, which is __main__ under `python -m`)
_REPO = next(p.parent for p in Path(__file__).resolve().parents if p.name == "src")


class Line(NamedTuple):
    """One timed step. START is a time.time() value; COMMIT "HEAD" is this checkout's (None: unknown); CARD None is
    the I-NNN of this checkout's branch, if it has one."""
    step: str
    kind: str
    start: float
    seconds: float
    card: str | None = None
    commit: str | None = "HEAD"


def _gitdir(root: Path) -> Path | None:
    g = root / ".git"
    if g.is_file():
        g = Path(g.read_text(encoding="utf-8").split("gitdir:", 1)[1].strip())
    return g if g.is_dir() else None


def _common(g: Path) -> Path:
    c = g / "commondir"
    return (g / c.read_text(encoding="utf-8").strip()).resolve() if c.is_file() else g


def head(root: Path | None = None) -> tuple[str | None, str | None]:
    """(HEAD's commit, short; its branch or None) of the checkout ROOT (default: this code's), from the files."""
    g = _gitdir(root or _REPO)
    if g is None:
        return None, None
    ref = (g / "HEAD").read_text(encoding="utf-8").strip()
    if not ref.startswith("ref: "):
        return ref[:10], None
    name = ref[5:]
    for d in (g, _common(g)):
        if (d / name).is_file():
            return (d / name).read_text(encoding="utf-8").strip()[:10], name.removeprefix("refs/heads/")
    packed = _common(g) / "packed-refs"
    lines = packed.read_text(encoding="utf-8").splitlines() if packed.is_file() else []
    return next((ln[:10] for ln in lines if ln.endswith(" " + name)), None), name.removeprefix("refs/heads/")


def home(root: Path | None = None) -> Path | None:
    """The main checkout of ROOT (default: this code's checkout), also from a worktree; None outside a git checkout."""
    g = _gitdir(root or _REPO)
    return _common(g).parent if g is not None else None


def record_path(root: Path | None = None) -> Path | None:
    """The main checkout's logs/timings.jsonl; None outside a git checkout."""
    h = home(root)
    return h / RECORD if h is not None else None


def card_of(*texts: str | None) -> str | None:
    """The first I-NNN (or iNNN, as job and branch names write it) in TEXTS, as I-NNN."""
    return next((f"I-{m.group(1)}" for t in texts if t is not None for m in [CARD_RE.search(t)] if m), None)


def record(line: Line, path: Path | None = None) -> None:
    """Append LINE to PATH (default: the main checkout's record), best-effort (the module docstring)."""
    with contextlib.suppress(Exception):    # best-effort by design: rule 4's stated exception (module docstring)
        if path is None and "PYTEST_CURRENT_TEST" in os.environ:
            return                          # a test's run of a tool never writes the real record
        commit, branch = head()
        target = path or record_path()
        if target is None:
            return
        text = json.dumps({"step": line.step, "kind": line.kind, "start": iso(line.start),
                           "seconds": round(line.seconds, 3),
                           "card": line.card if line.card is not None else card_of(branch),
                           "commit": commit if line.commit == "HEAD" else line.commit}, ensure_ascii=False) + "\n"
        target.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
        try:
            os.write(fd, text.encode("utf-8"))
        finally:
            os.close(fd)


def iso(t: float) -> str:
    return datetime.datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


@contextlib.contextmanager
def timed(step: str, kind: str, card: str | None = None) -> Generator[None]:
    """Record the time the block takes (also when it raises or exits)."""
    t0, w0 = time.time(), time.perf_counter()
    try:
        yield
    finally:
        record(Line(step, kind, t0, time.perf_counter() - w0, card))


def time_command(script: str, args: list[str], long: tuple[str, ...] = ()) -> None:
    """At exit, record this process's command (SCRIPT and the first of ARGS that is not an option: its subcommand)
    when it ran longer than CLI_MIN_S, from the process's start (its imports included); its card is the first I-NNN
    in ARGS, else the branch's. Not when ARGS hold a word of LONG (a command long by design, which the caller names),
    nor under pytest (a test that calls a CLI's main would record at the session's end)."""
    if "PYTEST_CURRENT_TEST" in os.environ or set(args) & set(long):
        return
    step = f"{script} {next((a for a in args if not a.startswith('-')), '')}".strip()

    def done() -> None:
        with contextlib.suppress(Exception):    # best-effort (module docstring)
            t0 = process_start()
            if (s := time.time() - t0) > CLI_MIN_S:
                record(Line(step, "cli", t0, s, card_of(*args)))
    atexit.register(done)


def cli(script: str, main: Callable[[], Any], long: tuple[str, ...] = ()) -> Any:
    """A CLI's entry point (`timings.cli("nb.py", main)` under `if __name__ == "__main__"`): its command timed
    (time_command, on sys.argv), then MAIN run; MAIN's result."""
    time_command(script, sys.argv[1:], long)
    return main()


def process_start() -> float:
    """This process's start (a time.time() value): on Windows from GetProcessTimes (~7 ms; psutil's import costs
    ~40 ms), elsewhere from psutil."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.GetProcessTimes.argtypes = [wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4]
        ft = [wintypes.FILETIME() for _ in range(4)]
        if not k.GetProcessTimes(k.GetCurrentProcess(), *[ctypes.byref(f) for f in ft]):
            raise OSError("GetProcessTimes failed")
        return ((ft[0].dwHighDateTime << 32) | ft[0].dwLowDateTime) / 1e7 - 11644473600   # 100 ns since 1601
    import psutil
    return psutil.Process().create_time()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """The objects of a JSON-lines file (none when it is missing); a garbled line is skipped."""
    out = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if path.is_file() else []:
        with contextlib.suppress(ValueError):
            if isinstance(r := json.loads(ln), dict):
                out.append(r)
    return out


def read(path: Path) -> list[dict[str, Any]]:
    """The record's lines; a garbled line, or one without a step, kind, seconds and an ISO start, is skipped."""
    out = []
    for r in read_jsonl(path):
        with contextlib.suppress(ValueError, TypeError):
            if (isinstance(r.get("step"), str) and isinstance(r.get("kind"), str)
                    and isinstance(r.get("seconds"), (int, float))):
                datetime.datetime.fromisoformat(r["start"])
                out.append(r)
    return out


def status_line(verdict: Path, now: float | None = None) -> str:
    """The verdict as one line: "Timing: nightly <date>: N over 2x their median, top: ..."; "nightly didn't run" when the
    verdict is missing, unreadable or older than STALE_H hours."""
    try:
        v = json.loads(verdict.read_text(encoding="utf-8"))
        age_h = ((now or time.time()) - datetime.datetime.fromisoformat(v["written"]).timestamp()) / 3600
    except (OSError, ValueError, KeyError, TypeError):
        return f"Timing: nightly didn't run (no readable verdict, {verdict.name})"
    if age_h > STALE_H:
        return f"Timing: nightly didn't run (the last verdict is {age_h:.0f} h old, {v['day']})"
    top = ", ".join(f"{t['step']} {t['seconds']:.0f} s" for t in v["top"][:3]) or "nothing recorded"
    return f"Timing: nightly {v['day']}: {len(v['slower'])} over 2x their median, top: {top}"


# --- the pytest plugin (the nightly: run_tests adds -p cuneiform.processes.timings) ----------------------------------

_TESTS: dict[str, list[float]] = {}


def pytest_runtest_logreport(report: Any) -> None:   # strict-ok: unused-symbol pytest calls it (the nightly: -p)
    """Each test's setup, call and teardown summed; recorded at its teardown when over TEST_MIN_S (in the controller
    only: xdist's workers' reports arrive there too)."""
    if PLUGIN_ENV not in os.environ or "PYTEST_XDIST_WORKER" in os.environ:
        return
    t = _TESTS.setdefault(report.nodeid, [report.start, 0.0])
    t[1] += report.duration
    if report.when == "teardown" and (t := _TESTS.pop(report.nodeid))[1] > TEST_MIN_S:
        record(Line(report.nodeid, "test", t[0], t[1]), record_path())


# The hook's steps whose time depends on the commit's tier, recorded as "STEP (TIER)": a docs-only commit's hook takes
# ~10-15 s, a code commit's runs the tests (minutes), a merge's runs none; one median of them all flagged most code
# commits at 20-90x it (I-550). cuneiform.timed --hook says the tier.
TIERED = ("pre-commit (whole hook)", "pre-commit tests")


def hook_main(lines: list[str], checkout: Path, tier: str) -> int:
    """The commit hook's steps in CHECKOUT (its HEAD and branch's card recorded), one "step<TAB>start<TAB>end" line
    each (bash's EPOCHREALTIME, whose decimal mark follows the locale; .githooks/timing, through cuneiform.timed
    --hook run by the main checkout's interpreter for a commit in any worktree); other lines are skipped. TIERED steps
    are named with the commit's TIER."""
    with contextlib.suppress(Exception):    # best-effort (module docstring)
        commit, branch = head(checkout)
        for ln in lines:
            with contextlib.suppress(ValueError):
                step, t0, t1 = (x.replace(",", ".") for x in ln.rstrip("\n").split("\t"))
                record(Line(f"{step} ({tier})" if step in TIERED else step, "commit", float(t0),
                            float(t1) - float(t0), card_of(branch), commit))
    return 0
