"""The work queue, notebook/QUEUE.md: what runs next, in one file (order = priority), edited through nb.py.

    # Work queue (...)
    ## GPU  (...)
    - I-207 jobs/specs/i207_ur3_rebuild.py @8e562010ba19c9f42f32df2ec44b15456b549aa0  — Ur III data rebuild
    - I-208 jobs/specs/i208_profile.py @8e562010ba19c9f42f32df2ec44b15456b549aa0 [independent]  — a profile
    ## CPU  (...)
    - I-126 [running claude] prepare the one-time NB test read
    - I-063 checkpoint averaging

One line per item: `- `, the idea id, on a GPU line the job (its spec, jobs/specs/<name>.py; a job written before
IDEAS I-525 by its old wrapper's name, jobs/<yyyy-mm-dd>_<topic>.sh) and then the commit it runs at, `@` and the full
hash (IDEAS I-590: resolved and checked when the line is queued, `nb.py queue ... --ref`; job_at) and optionally the
marker `[independent]` (IDEAS I-669: set at queueing by `nb.py queue --independent`, never inferred from the order: the
line's job reads no output of another queued GPU line, so the runner may start it while an earlier line's failure
waits for `runner.py resume`, under the conditions scripts/docs/runner.py names; a line without it waits, as before),
on a CPU line an optional running marker naming the agent that runs it, `[running claude]` or `[running openai]`
(IDEAS I-617: the two agents share the queue), then a short note (a leading `—` or `-` is dropped). A GPU line has no
running marker: whether its job runs is read from the process list, never written down. The commit is the job's whole code: the runner makes the
job's worktree there, whatever main holds when it starts, so a merge never changes a queued job; re-queueing the line
at another commit is the only way to move it to newer code. Blank lines, `#` headings and one-line `<!-- -->` comments are
allowed; anything else stops the parse (QueueError), so a typo never silently drops a line.

This module is used by everything that reads the queue: scripts/docs/runner.py (the adapter to pueue, which runs the
GPU lines: IDEAS I-377), scripts/docs/workqueue_view.py (the live view), scripts/docs/build_ideas.py (IDEAS.md's order
of work and the drift check), scripts/docs/nb.py (queue / move / running / idle / unqueue: the file's editors, IDEAS
I-434). It also holds the runner's records (job_state: finished, failed or ready) and a process command-line
reader. Stdlib only."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform.paths import git_objects as GO, repo_files as AR

if TYPE_CHECKING:
    from collections.abc import Sequence

QUEUE_FILE = "notebook/QUEUE.md"
ID_RE = re.compile(r"I-\d{3}")
JOB_PATH_RE = re.compile(f"{AR.SPEC_JOB.pattern}|{AR.WRAPPER_JOB.pattern}")   # a GPU line's job
COMMIT_RE = re.compile(r"@([0-9a-f]{40})")      # a GPU line's commit, after its job (IDEAS I-590)
QUEUE_STATUSES = ("running", "next", "blocked", "evergreen")   # a card in QUEUE.md has one of these
ACTIVE_STATUSES = ("running", "next")                            # a card with one of these must be in QUEUE.md
LANES = ("execution", "research")
# Older runners reparse the live queue on exit. A comment keeps their GPU sync compatible.
RESEARCH = "<!-- CPU: Research -->"
CPU_HEADER = "## CPU Execution (independent of Research below, each ordered by priority)"
SECTIONS = ("gpu", "cpu")
AGENTS = ("claude", "openai")   # who runs a CPU line: its marker `[running <agent>]` (IDEAS I-617)
MARK_RE = re.compile(r"\[running (" + "|".join(AGENTS) + r")\]")
INDEPENDENT = "[independent]"   # a GPU line's marker, right after its commit (IDEAS I-669)
STRAY_MARK_RE = re.compile(r"\[running(?: [^\]\s]+)?\]")   # a marker anywhere else (`[running]`, `[running bob]`)


class QueueError(ValueError):
    pass


@dataclass(frozen=True)
class Line:
    section: str            # "gpu" or "cpu"
    idea: str               # I-NNN
    job: str | None         # the job on a GPU line (JOB_PATH_RE)
    running: str | None     # the agent of a CPU line's `[running <agent>]` (AGENTS); None: not running
    note: str
    lineno: int             # 1-based line in QUEUE.md
    commit: str | None = None   # the full hash a GPU line's job runs at (COMMIT_RE); None on a CPU line
    independent: bool = False   # a GPU line marked INDEPENDENT (IDEAS I-669); never on a CPU line

    @property
    def name(self) -> str | None:
        return AR.job_name(self.job) if self.job else None

    def render(self) -> str:
        bits = [f"- {self.idea}"]
        if self.job:
            bits.append(self.job)
        if self.commit:
            bits.append(f"@{self.commit}" + (f" {INDEPENDENT}" if self.independent else ""))
        if self.running:
            bits.append(f"[running {self.running}]")
        s = " ".join(bits)
        if self.note:
            s += ("  — " if self.job else " ") + self.note
        return s


@dataclass(frozen=True)
class GpuLine(Line):
    """A GPU line: it always names its job and the commit it runs at (parse refuses one that does not)."""
    job: str
    commit: str

    def __post_init__(self) -> None:
        if not (self.commit and COMMIT_RE.fullmatch(f"@{self.commit}")):
            raise QueueError(f"GPU line {self.idea} {self.job}: its commit is {self.commit!r}, not a full hash")

    @property
    def name(self) -> str:
        return AR.job_name(self.job)


@dataclass
class Queue:
    gpu: list[GpuLine]
    cpu: list[Line]
    divider: int = 0

    def lane(self, line: Line) -> str:
        return "research" if self.divider and line.lineno > self.divider else "execution"

    def in_lane(self, lane: str) -> list[Line]:
        return [line for line in self.cpu if self.lane(line) == lane]

    def lines(self) -> list[Line]:
        return [*self.gpu, *self.cpu]

    def ideas(self) -> set[str]:
        return {ln.idea for ln in self.lines()}

    def of(self, idea: str) -> list[Line]:
        return [ln for ln in self.lines() if ln.idea == idea]


def _divider(text: str, errors: list[str]) -> int:
    """Return the Research boundary. Legacy CPU-only queues contain no divider."""
    section = ""
    divider = 0
    for n, raw in enumerate(text.split("\n"), 1):
        row = raw.strip()
        if row.startswith("## "):
            section = row.split()[1].lower()
        if row.lower().startswith("<!-- cpu:"):
            if row != RESEARCH or section != "cpu" or divider:
                errors.append(f"line {n}: expected a single {RESEARCH} inside CPU")
            divider = n
    if CPU_HEADER in text and not divider:
        errors.append(f"missing {RESEARCH}")
    return divider


def parse(text: str) -> Queue:
    """QUEUE.md text -> Queue. Every malformed line is reported at once (QueueError), none is skipped."""
    q, errors, section, seen = Queue([], []), [], None, set()
    for n, raw in enumerate(text.split("\n"), 1):
        s = raw.strip()
        if not s or (s.startswith("<!--") and s.endswith("-->")):
            continue
        if s.startswith("## "):
            words = s[3:].split()
            word = words[0].lower() if words else ""
            if word not in SECTIONS:
                errors.append(f"line {n}: unknown section {s!r} (the sections are `## GPU` and `## CPU`)")
            elif word in seen:
                errors.append(f"line {n}: a second `## {word.upper()}` section")
            section = word
            seen.add(word)
            continue
        if s.startswith("#"):
            if section is not None:
                errors.append(f"line {n}: a `#` heading inside the {section.upper()} list: {s!r}")
            continue
        if not s.startswith("- "):
            errors.append(f"line {n}: not an item (`- I-NNN ...`), a heading or a blank line: {s!r}")
            continue
        if section not in SECTIONS:
            errors.append(f"line {n}: an item outside `## GPU` / `## CPU`: {s!r}")
            continue
        got = item(s, n, section)
        if isinstance(got, str):
            errors.append(f"line {n}: {got}: {s!r}")
        elif isinstance(got, GpuLine):
            q.gpu.append(got)
        else:
            q.cpu.append(got)
    q.divider = _divider(text, errors)
    missing = [s.upper() for s in SECTIONS if s not in seen]
    if missing:
        errors.append(f"missing section(s): {', '.join('## ' + m for m in missing)}")
    jobs = [ln.job for ln in q.gpu]
    errors += [f"job {j} is queued twice" for j in sorted({j for j in jobs if jobs.count(j) > 1})]
    cpu = [ln.idea for ln in q.cpu]
    errors += [f"{i} is on the CPU list twice" for i in sorted({i for i in cpu if cpu.count(i) > 1})]
    if errors:
        raise QueueError("notebook/QUEUE.md: " + "; ".join(errors))
    return q


def item(s: str, n: int, section: str) -> Line | str:
    """One item S (`- I-NNN ...`, line N) of SECTION as a Line (a GpuLine in the GPU list), or what is wrong with it."""
    toks = s[2:].split()
    if not toks or not ID_RE.fullmatch(toks[0]):
        return "an item starts with its idea id (I-NNN)"
    idea, rest = toks[0], toks[1:]
    if section == "cpu":
        if rest and JOB_PATH_RE.fullmatch(rest[0]):
            return "a CPU line names no job (the runner starts GPU lines only)"
        running = m.group(1) if (m := MARK_RE.fullmatch(" ".join(rest[:2]))) else None
        note = re.sub(r"^(—|--|-)\s*", "", " ".join(rest[2 if m else 0:]))
        return (f"{INDEPENDENT} marks a GPU line, after its commit" if INDEPENDENT in note else
                f"a running marker is {' or '.join(f'`[running {g}]`' for g in AGENTS)}, right after the id"
                if STRAY_MARK_RE.search(note) else Line("cpu", idea, None, running, note, n))
    if not rest or not JOB_PATH_RE.fullmatch(rest[0]):
        return "a GPU line names its job (jobs/specs/<name>.py) after the id"
    m = COMMIT_RE.fullmatch(rest[1]) if len(rest) > 1 else None
    if m is None:
        return "a GPU line records the commit its job runs at after the job (@ and the full hash; `nb.py queue` writes it)"
    # INDEPENDENT right after the commit, its own word (nb.py before I-669 re-renders a marked line with a dash before it)
    note, marked = re.subn(rf"^{re.escape(INDEPENDENT)}(?:\s+(?:—|--|-)?\s*|$)", "", re.sub(r"^(—|--|-)\s*", "", " ".join(rest[2:])))
    return (f"the {INDEPENDENT} marker goes right after the commit" if INDEPENDENT in note else
            "a running marker is for CPU lines; a GPU job's state comes from the process list"
            if STRAY_MARK_RE.search(note) else GpuLine("gpu", idea, rest[0], None, note, n, m.group(1), marked > 0))


def load(root: Path) -> Queue:
    p = Path(root) / QUEUE_FILE
    if not p.is_file():
        raise QueueError(f"{QUEUE_FILE} not found under {root}")
    return parse(p.read_text(encoding="utf-8"))


def load_head(root: Path, at: str = "HEAD") -> Queue:
    """QUEUE.md as committed at the checkout's HEAD (or AT): what pueue's gpu group runs (scripts/docs/runner.py sync,
    IDEAS I-377, reads it at jobrun.head: on a merge_branch batch, the branch it lands on); an edit takes effect when it
    is committed."""
    import subprocess
    r = subprocess.run(["git", "-C", str(root), "show", f"{at}:{QUEUE_FILE}"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=60, stdin=subprocess.DEVNULL, check=False)
    if r.returncode:
        raise QueueError(f"{QUEUE_FILE} at HEAD of {root} cannot be read: {r.stderr.strip()[:300]}")
    return parse(r.stdout)


# --- the commit a GPU line runs at (IDEAS I-590) -------------------------------------------------------------------

DEFAULT_REF = "refs/heads/main"   # nb.py queue without --ref: main's HEAD as it is then
# how a failed job reruns (the runner's pauses): its line's commit is its code, so a fix in code is re-queued first
REQUEUE = ("`nb.py unqueue` and `nb.py queue --ref <the fixed commit>` when the fix is in code (a job runs its line's "
           "commit), then `runner.py resume`")
# the pre-I-525 job library's refusal of a job without its wrapper (jobs/<name>.sh): a spec line cannot run there
WRAPPER_NEEDED = ("src/cuneiform/jobs/__main__.py", "a job runs from its wrapper")


# the repository whose commits a queue copy outside git names (.githooks/regenerate builds the staged sources in a
# temporary folder and sets it): its git dir; unset, ROOT's own git is asked
GIT_DIR_ENV = "CUNEIFORM_QUEUE_GIT_DIR"


def _git(root: Path, *args: str) -> tuple[int, str]:
    import os
    import subprocess
    where = ["--git-dir", os.environ[GIT_DIR_ENV]] if os.environ.get(GIT_DIR_ENV) else ["-C", str(root)]
    r = subprocess.run(["git", *where, *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=60, stdin=subprocess.DEVNULL, check=False)
    return r.returncode, r.stdout


def commit_of(ref: str, root: Path) -> str:
    """REF (a hash, branch or tag) -> the full hash of its commit in ROOT's git; QueueError when it names none."""
    code, out = _git(root, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}")
    if code or not COMMIT_RE.fullmatch(f"@{out.strip()}"):
        raise QueueError(f"{ref!r} names no commit in {root}'s git")
    return out.strip()


# job_at's answers for commits main already holds: a commit's files never change and main only moves forward, so the
# answer stands for the process's life (a queue rebuild asks it for every GPU line, IDEAS I-507)
_JOB_AT: dict[tuple[str, str, str, str], str] = {}


def job_at(job: str, commit: str, root: Path) -> str:
    """_job_at, remembered once COMMIT is on main (_JOB_AT); a refusal or a commit off main is asked again each time."""
    import os
    key = (job, commit, str(root), os.environ.get(GIT_DIR_ENV, ""))
    if key not in _JOB_AT:
        spec, on_main = _job_at(job, commit, root)
        if not on_main:
            return spec
        _JOB_AT[key] = spec
    return _JOB_AT[key]


def _job_at(job: str, commit: str, root: Path) -> tuple[str, bool]:
    """(The spec JOB runs at COMMIT (a repo path), whether main holds COMMIT), checked in ROOT's git: the commit exists
    and holds the job. A spec line's commit holds its spec and a job library that runs a spec without a wrapper (from
    IDEAS I-525 on); a line queued before I-525 (jobs/<yyyy-mm-dd>_<topic>.sh) needs that wrapper at the commit (the
    library there may require it) and runs the spec the wrapper there ran (repo_files.WRAPPER_RUN). Anything else stops
    (QueueError)."""
    import os
    spec_line, git_dir = AR.SPEC_JOB.fullmatch(job) is not None, os.environ.get(GIT_DIR_ENV, "")
    got = GO.objects(root, [commit, f"{commit}:{WRAPPER_NEEDED[0] if spec_line else job}"]
                     + ([f"{commit}:{job}"] if spec_line else []), git_dir)   # one git process (IDEAS I-618)
    if got[0] is None or got[0][0] != "commit":
        raise QueueError(f"{job}: commit {commit} is not in {root}'s git (gone with its branch?): re-queue the job at a "
                         f"commit that exists (`nb.py queue ... --ref`)")
    on_main = not _git(root, "merge-base", "--is-ancestor", commit, DEFAULT_REF)[0]
    # held by a ref, git never prunes it: a branch, a tag, or a remote-tracking branch (a clone of the repository, as
    # the nightly's archive pass and the Linux CI make, holds a line queued at an agent branch's commit only there)
    if not on_main and not _git(root, "for-each-ref", "--count=1", "--contains", commit, "refs/heads",
                                "refs/tags", "refs/remotes")[1].strip():
        raise QueueError(f"{job}: commit {commit[:10]} is on no branch or tag (git may prune it before the job runs): "
                         f"re-queue the job at a commit a branch holds")
    if spec_line:
        spec = job
        lib = GO.blob(got[1])
        if lib is not None and WRAPPER_NEEDED[1] in lib:
            raise QueueError(f"{job}: commit {commit[:10]} is older than I-525: its job library runs a job only from "
                             f"its wrapper (jobs/<name>.sh); queue the job at a later commit")
    elif AR.WRAPPER_JOB.fullmatch(job):
        text = GO.blob(got[1])
        if text is None:
            raise QueueError(f"{job}: commit {commit[:10]} does not hold this wrapper")
        code = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        m = AR.WRAPPER_RUN.fullmatch(code[0].strip()) if len(code) == 1 else None
        if m is None:
            raise QueueError(f"{job}: at {commit[:10]} it is a bash job or a wrapper that ran more than its spec: it "
                             f"does not run; queue a spec, jobs/specs/<name>.py")
        spec = m.group(1)
    else:
        raise QueueError(f"{job}: not a job (jobs/specs/<name>.py, or jobs/<yyyy-mm-dd>_<topic>.sh)")
    if GO.blob(got[2] if spec_line else GO.objects(root, [f"{commit}:{spec}"], git_dir)[0]) is None:
        raise QueueError(f"{job}: commit {commit[:10]} does not hold its spec {spec} (commit the spec, then queue it)")
    return spec, on_main


# --- editing (nb.py queue / move / running / idle / unqueue): edits touch only the lines concerned --------------

def checked(text: str) -> str:
    """TEXT, once it parses as a queue (QueueError if not): every edit's result passes through here."""
    parse(text)
    return text


def insert_line(text: str, line: Line, at: int | None = None, *, lane: str = "execution") -> str:
    """Insert `line` into its section at 1-based position `at` (None or past the end: last)."""
    q = parse(text)
    rows = text.split("\n")
    if lane not in LANES or (line.job and lane != "execution"):
        raise QueueError(f"invalid CPU lane {lane!r}")
    if lane == "research" and not q.divider:
        raise QueueError("missing Research divider")
    lst = q.gpu if line.section == "gpu" else q.in_lane(lane)
    if lst and at is not None and 1 <= at <= len(lst):
        idx = lst[at - 1].lineno - 1
    elif lst:
        idx = lst[-1].lineno
    elif lane == "research":
        idx = q.divider
    else:
        idx = next(i for i, r in enumerate(rows) if r.strip().lower().startswith(f"## {line.section}")) + 1
    rows.insert(idx, line.render())
    return checked("\n".join(rows))


def remove_lines(text: str, lines: Sequence[Line]) -> str:
    drop = {ln.lineno for ln in lines}
    return checked("\n".join(r for n, r in enumerate(text.split("\n"), 1) if n not in drop))


def replace_line(text: str, old: Line, new: Line) -> str:
    rows = text.split("\n")
    rows[old.lineno - 1] = new.render()
    return checked("\n".join(rows))


def reorder(text: str, lines: Sequence[Line], order: Sequence[Line]) -> str:
    """Re-rank LINES (lines of one section, as parsed from TEXT) in place: their rows, top to bottom, take the lines of
    ORDER (a permutation of LINES); every other row stays where it is (nb.py move: finished GPU lines and the running
    one keep their rows). The result is parsed, and its section must hold the same lines as before."""
    q = parse(text)
    if {ln.section for ln in lines} | {ln.section for ln in order} not in ({"gpu"}, {"cpu"}):
        raise QueueError("a reorder takes the lines of one section")
    if len({q.lane(ln) for ln in lines if not ln.job}) > 1:
        raise QueueError("a reorder takes one CPU lane")
    key = lambda ln: (ln.idea, ln.job, ln.commit, ln.independent, ln.running, ln.note, ln.lineno)  # noqa: E731
    if sorted(map(key, lines)) != sorted(map(key, order)) or len(set(map(key, lines))) != len(lines):
        raise QueueError("a reorder must keep every line exactly once")
    section = lines[0].section if lines else "gpu"
    now = {ln.lineno: ln for ln in (q.gpu if section == "gpu" else q.cpu)}
    if any(now.get(ln.lineno) != ln for ln in lines):
        raise QueueError("a reorder names lines that are not in the text as given (it changed since it was read?)")
    rows = text.split("\n")
    for row, ln in zip(sorted(ln.lineno for ln in lines), order):
        rows[row - 1] = ln.render()
    out = "\n".join(rows)
    after = parse(out)
    strip = lambda ls: sorted((ln.idea, ln.job, ln.commit, ln.independent, ln.running, ln.note)  # noqa: E731
                              for ln in ls)
    if strip(after.gpu) != strip(q.gpu) or strip(after.cpu) != strip(q.cpu):
        raise QueueError("a reorder changed what is queued")
    return out


def check(queue: Queue, root: Path, cards: dict) -> list[str]:
    """The drift check (pre-commit build and tests/jobs/test_workqueue.py): QUEUE.md against the idea cards, and each
    GPU line's commit against ROOT's git (job_at: it exists and holds the job). cards: idea id -> status. Returns the
    problems, empty when consistent."""
    root = Path(root)
    probs = []
    for ln in queue.lines():
        if ln.idea not in cards:
            probs.append(f"QUEUE.md line {ln.lineno}: {ln.idea} has no card (notebook/ideas/{ln.idea}.md)")
        elif cards[ln.idea] not in QUEUE_STATUSES:
            probs.append(f"QUEUE.md line {ln.lineno}: {ln.idea} has status {cards[ln.idea]}, but a queued card is "
                         f"{'/'.join(QUEUE_STATUSES)} (`nb.py unqueue {ln.idea}`, or set its status)")
        if ln.job:
            try:
                job_at(ln.job, str(ln.commit), root)
            except QueueError as e:
                probs.append(f"QUEUE.md line {ln.lineno}: {e}")
    # a wrapper stays in jobs/ only while a GPU line queued before I-525 names it: the runner that started that line's
    # run (older code, in memory) reads its job's wrapper at the run's end; once the line goes, so does the wrapper
    # that older runner also parses QUEUE.md at its run's end (its sync), and its parser knows only jobs/<name>.sh: a
    # spec line committed while such a run is open would stop it there and pause the queue
    old = [r["name"] for r in open_runs(read_state(root)) if str(r.get("script", "")).endswith(".sh")]
    if old:
        probs += [f"QUEUE.md line {ln.lineno}: {ln.job}: a spec line waits until the run of {', '.join(old)} has "
                  f"ended: the runner that started it (before I-525) reads only jobs/<name>.sh lines at its end"
                  for ln in queue.gpu if AR.SPEC_JOB.fullmatch(ln.job)]
    named = {ln.job for ln in queue.gpu}
    probs += [f"jobs/{p.name}: a job wrapper no GPU line names: delete it (IDEAS I-525: a job is its spec)"
              for p in sorted((root / AR.JOBS).glob("*.sh")) if f"{AR.JOBS}/{p.name}" not in named]
    queued = queue.ideas()
    for iid, status in sorted(cards.items()):
        if status in ACTIVE_STATUSES and iid not in queued:
            probs.append(f"{iid} has status {status} but is not in notebook/QUEUE.md (`nb.py queue {iid}`, or set "
                         f"it to open/blocked)")
    return probs


# --- process lists ------------------------------------------------------------------------------------------------

def split_cmd(cmd: str) -> list[str]:
    """A command line -> words; a leading quoted executable (`"C:\\Program Files\\...\\python.exe" -m ...`, as
    Win32_Process gives it) stays one word. Later quotes are not interpreted."""
    cmd = cmd.strip()
    if cmd.startswith('"'):
        end = cmd.find('"', 1)
        if end > 0:
            return [cmd[1:end]] + cmd[end + 1:].split()
    return cmd.split()


LAUNCHERS = ("python", "uv", "cuneiform-job")   # what runs the job library (an executable's name, any suffix)


def job_of_cmd(cmd: str) -> str | None:
    """The job a process runs, or None: the job library on a job, `[uv run] python -m cuneiform.jobs SPEC --job NAME
    ...` (as the runner starts it; a rehearsal or plan of it too) or `cuneiform-job SPEC --job NAME ...`: NAME. A
    process whose command line merely mentions a job (`grep`, `tail -f logs/x.log`, a shell's `-c` string) is not
    running it: the executable itself must be python, uv or cuneiform-job."""
    w = [x.strip("\"'") for x in split_cmd(cmd)]
    if not w:
        return None
    exe = re.split(r"[\\/]", w[0])[-1].lower().removesuffix(".exe")
    if not exe.startswith(LAUNCHERS):
        return None
    # python's first -m or -c ends its options: the program is the module cuneiform.jobs, not a -c string naming it
    mc = next((i for i, x in enumerate(w) if x in ("-m", "-c")), None)
    lib = exe.startswith("cuneiform-job") or (mc is not None and w[mc:mc + 2] == ["-m", "cuneiform.jobs"])
    if not lib or "--job" not in w or w.index("--job") + 1 >= len(w):
        return None
    return w[w.index("--job") + 1]


# --- logs ---------------------------------------------------------------------------------------------------------

XTRACE_DONE_RE = re.compile(rb"^\++ echo JOB_DONE$")


def log_state(path: Path) -> str:
    """The state of a job log, for the runner's end check:
    - 'done': the last non-empty line is exactly JOB_DONE (counts on its own: jobs finished before the runner existed);
    - 'echoed': the last line is something else, but the log holds a bash job's own `echo JOB_DONE` (the jobs before
      IDEAS I-525): a bash xtrace line `+ echo JOB_DONE` immediately followed by a line that is exactly JOB_DONE.
      Output buffered by a child (the WSL detector, 2026-11-28 i126-nb-tests-once: 1,361 lines flushed after JOB_DONE)
      can land after it. This counts as done only together with exit code 0 (`ends_done`), never on its own;
    - 'failed': the log exists with neither (a bare JOB_DONE line with other output after it and no xtrace before it
      is not enough: the marker must be the script's own echo);
    - 'none': there is no log.
    A log the archive moved (logs/archive/<yyyy-mm>/, cuneiform.paths.repo_files) is found by its name under logs/."""
    path = Path(path)
    if not path.is_file() and path.parent.name == "logs":
        path = AR.log_file(path.name, path.parent.parent)
    if not path.is_file():
        return "none"
    with path.open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 4096))
        lines = [ln.strip() for ln in f.read().replace(b"\r", b"\n").split(b"\n") if ln.strip()]
    if lines and lines[-1] == b"JOB_DONE":
        return "done"
    prev = b""
    with path.open("rb") as f:
        for raw in f:
            for ln in raw.replace(b"\r", b"\n").split(b"\n"):
                ln = ln.strip()
                if not ln:
                    continue
                if ln == b"JOB_DONE" and XTRACE_DONE_RE.match(prev):
                    return "echoed"
                prev = ln
    return "failed"


def ends_done(log: str | None, exit_code: int | None) -> bool:
    """The runner's end check. A run's end counts as JOB_DONE when its log ends with JOB_DONE ('done'), or when the
    job script's own `echo JOB_DONE` is in the log with other output after it ('echoed') AND the run exited 0. A run
    with exit 0 and no JOB_DONE line is not done (it pauses), nor is an 'echoed' log without exit 0."""
    return log == "done" or (log == "echoed" and exit_code == 0)


def log_states(root: Path, jobs: list[str | None] | list[str]) -> dict[str, str]:
    """{job name: log_state of its log, logs/<name>.log} for JOBS (as QUEUE.md names them): what line_states and
    job_state read (runner.py, nb.py's queue commands, cuneiform.runner.queue_commands). Every GPU line names a job (parse), so a
    None here is a caller's bug and stops."""
    if None in jobs:
        raise QueueError(f"log_states: a job given as None ({jobs})")
    return {AR.job_name(j): log_state(Path(root) / "logs" / f"{AR.job_name(j)}.log") for j in jobs if j is not None}


# --- the runner's records (logs/runner_state.jsonl, written by scripts/docs/runner.py task and sync) ------------

def end_ok(r: dict) -> bool:
    return bool(r.get("job_done")) and r.get("exit") in (0, None)


def open_runs(records: list) -> list[dict]:
    ended = {r["run"] for r in records if r.get("event") == "end"}
    return [r for r in records if r.get("event") == "start" and r["run"] not in ended]


def unresolved_pause(records: list) -> dict | None:
    """The last pause record not followed by a resume, or None."""
    last = None
    for r in records:
        if r.get("event") == "pause":
            last = r
        elif r.get("event") == "resume":
            last = None
    return last


def job_state(name: str, records: list, logs: dict) -> str:
    """finished | failed | ready, from the runner's records and the job's log.
    - finished: a recorded run ended with JOB_DONE (and exit 0, or no exit code read), or the log ends with JOB_DONE
      (so jobs finished before the runner existed count).
    - failed: its last recorded run ended without JOB_DONE, or its log exists without JOB_DONE and the runner never
      ran it (started by hand, then failed or stopped; an 'echoed' log counts here too: without the runner's exit code
      a JOB_DONE with other output after it is not enough); either way not followed by a resume of that job.
    - ready: otherwise (never run, or resumed after a failure)."""
    mine = [r for r in records if r.get("name") == name and r.get("event") in ("start", "end", "pause", "resume")]
    ends = [r for r in mine if r["event"] == "end"]
    if any(end_ok(e) for e in ends) or logs.get(name) == "done":
        return "finished"
    if mine and mine[-1]["event"] == "resume":
        return "ready"
    if ends and not end_ok(ends[-1]):
        return "failed"
    if logs.get(name) in ("failed", "echoed") and not any(r["event"] == "start" for r in mine):
        return "failed"
    return "ready"


def code_of(start: dict) -> str:
    """Which code a runner's run uses, from its start record (IDEAS I-318): the commit its job worktree is pinned at
    (its queue line's since IDEAS I-590; main's HEAD at the start before), or the checkout's live code (the old
    runner's --in-place, and every run started before the worktrees)."""
    if start.get("launch") == "worktree":
        return f"commit {start.get('commit', '?')[:10]}, worktree {start.get('worktree', '(not made)')}"
    if start.get("launch") == "in-place":
        return "in place: the checkout's live code (runner --in-place)"
    return "in place: the checkout's live code (started before I-318)"


def line_states(queue: Queue, records: list, logs: dict, tasks: list | None) -> list[tuple[Line, str]]:
    """Each GPU line with running | finished | failed | next | waiting | not queued (the view of
    scripts/docs/workqueue_view.py and runner.py status). TASKS: pueue's tasks (cuneiform.runner.pueue_client.Task) of the gpu
    group, or None when pueue could not be read (running then comes from the open runs of the records alone, and no
    line is called not queued). `next` is the line pueue starts next; `not queued` a line that is not finished and
    that pueue does not hold (drift: `runner.py sync`)."""
    running = ({t.label for t in tasks if t.active} if tasks is not None else
               {r["name"] for r in open_runs(records)})
    waiting = [t.label for t in sorted((t for t in tasks or [] if t.waiting), key=lambda t: (-t.priority, t.id))]
    out = []
    for ln in queue.gpu:
        if ln.name is None:
            raise QueueError(f"a GPU line names no job: {ln.render()}")
        st = job_state(ln.name, records, logs)
        if ln.name in running:
            out.append((ln, "running"))
        elif st != "ready":
            out.append((ln, st))
        elif tasks is None:
            out.append((ln, "waiting"))
        elif ln.name in waiting:
            out.append((ln, "next" if waiting and waiting[0] == ln.name and not running else "waiting"))
        else:
            out.append((ln, "not queued"))
    return out


STATE_FILE = "logs/runner_state.jsonl"
ALERT_FILE = "logs/ALERT"       # one line while the GPU queue is paused or held (IDEAS I-225, I-377)
RESTART_FILE = "logs/RESTART_PENDING"   # one line while Windows has a restart pending (IDEAS I-469)
NOTIFY_FILE = "logs/runner_notify.log"  # one line per pause, pending restart, automatic resume (IDEAS I-469)
RESTART_CHECK_FILE = "logs/restart_check.json"   # the last pending-restart check: boot, when, answer (I-469)
RUNS_DIR = "logs/runner_runs"   # <run>.exit (the exit code), <run>.json (the pin), <run>.prep.log, <run>.log
NOT_LAUNCHED = "worktree not made"  # an end record's "how" when the job never started (its log was not opened)


def alert_line(kind: str, why: str, ts: float) -> str:
    """logs/ALERT's one line: when, the kind (paused: a job ended without JOB_DONE or could not start, the gpu group
    is paused until `runner.py resume`; held: a job waits for its files to be committed), and why."""
    why = why.strip().split("\n")[0].strip()
    return f"ALERT {time_s(ts)} runner {kind}: {why}\n"


def command_lines() -> list[str] | None:
    """The command lines of the machine's processes (Windows: Win32_Process through PowerShell; elsewhere `ps -eo
    args`), or None when they cannot be read. Used by the agent worktree sweep (a process naming a worktree keeps it)
    and the queue view (jobs running outside the queue)."""
    import os
    import subprocess
    if os.name == "nt":
        cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
               "Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }"]
    else:
        cmd = ["ps", "-eo", "args"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, errors="replace",
                           stdin=subprocess.DEVNULL, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode or not r.stdout.strip():
        return None
    return [ln for ln in r.stdout.split("\n") if ln.strip()]


def time_s(ts: float) -> str:
    import time
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def read_state(root: Path) -> list:
    """logs/runner_state.jsonl, oldest first ([] when the runner never ran). A line that is not JSON stops
    (QueueError): the records decide what is finished, so they are never read past."""
    import json
    p = Path(root) / STATE_FILE
    if not p.is_file():
        return []
    out = []
    for n, ln in enumerate(p.read_text(encoding="utf-8").split("\n"), 1):
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError as e:
                raise QueueError(f"{STATE_FILE} line {n} is not JSON ({e}): fix it by hand") from None
    return out


def card_of(job: str, text: str) -> str | None:
    """The card of the job script JOB (its text TEXT): I-NNN from its file name (_iNNN), else the first I-NNN of its
    first three lines (IDEAS I-417 cut C4)."""
    m = re.search(r"_i(\d{3})", Path(job).name) or re.search(r"I-(\d{3})", "\n".join(text.splitlines()[:3]))
    return f"I-{m.group(1)}" if m else None
