"""The archive (IDEAS I-352, I-369, after I-287): runs/, benchmark/, scripts/, notebook/ideas/ and logs/ show
what is current, filed by the archive pass on every commit (the pre-commit hook), so nobody has to remember to tidy
them. Old material stays where a resolver below finds it by its stable name.

The rules and the pass that applies them are cuneiform.archiving.rules and cuneiform.archiving.moves
(scripts/docs/archive.py is their command line); this module is the bottom layer they and every reader stand on.

The resolvers: every recorded path keeps its stable name (what findings, cards, models' meta.json, about.json,
runner records and the registry's source columns hold); these find it today:
  card_path(I-NNN), card_files()             notebook/ideas/I-NNN.md or notebook/ideas/closed/I-NNN.md
  job_spec(job), job_name(job)               a job is its spec (IDEAS I-525): jobs/specs/<name>.py, never moved; the
                                             data files jobs read sit in jobs/data/ (JOB_DATA), never moved
  run_dir(name), find_run, run_dirs()        runs/record/<name>, runs/active/<name>, runs/<name> (not filed yet; a
                                             fixture), runs/archive/<yyyy-mm>/<name>, runs/_archive/<name>; a new run:
                                             runs/active/<name>; run_dirs: every run wherever it sits;
                                             current_run_dirs: not the archived ones (what routine scans read)
  stable_path(p)                             runs/<folder>/<name>/... -> runs/<name>/... (what records keep)
  log_file(name), log_files()                logs/<name> or logs/archive/<yyyy-mm>/<name>
  script_file("scripts/f/x.py")              scripts/f/x.py or scripts/archive/f/x.py, or the module that runs in
                                             its place (script_modules.BY_PATH, the moves ledger; IDEAS I-719)
  benchmark_path(name), benchmark_rel        benchmark/<role>/<name> (index.json; "archive" for superseded files)
  resolve(path)                              any of these by its repo path (an existing path as it is).
Shell scripts: `uv run cuneiform-locate run-dir NAME | resolve PATH`. Code never builds
runs/<name> by hand (tests/repo/test_layout_guard.py). This module imports only the standard library at its
top (workqueue imports it).

Benchmark files (IDEAS I-287; the old benchfiles module, merged here in I-417 batch 2: the two called each other).
Every benchmark file keeps one name for life, its stable name `benchmark/<name>`: the name findings, run notes, job
scripts, summaries and the registry's source columns record. Since 2026-11-29 it lives in the folder of its role,
recorded in benchmark/index.json (the alias map: stable name -> folder):
  sets/       the frozen evaluation sets and the lists that belong to one set (its twins, non-tablets, seals, strata,
              labels)
  guards/     leakage lists across sets: near-copies, museum-number twins, training exclusions, near twins
  records/    what is in force: reads of record, the recipe, the current sets, the word models, the tablet issues
  revisions/  the gold revisions and the per-tablet labels of every set under each gold parse
  reports/    audit tables and hand labels written by one study
  archive/    superseded versions (name_vN beside a higher name_vM) that nothing reads by name any more, moved there
              by the archive rule (IDEAS I-352); their entry keeps its role, with "dir": "archive"
A file that a queued or running job opens by its stable path (`open("benchmark/x.json")` in a job's inline Python)
stays at the top of benchmark/ until that job has run: its index entry has "dir": "" and benchmark/INDEX.md (generated,
cuneiform.build_benchmark_index) lists the jobs that hold it.

benchmark_path(name) gives a file's location: name is the stable name with or without the "benchmark/" prefix, or a
path below a stable folder name ("report_apart_i302/new_hits.tsv"); a path already in a role folder
("sets/mb_splits_v0.json") is taken as it is. resolve_argument(p) does the same for a path argument (a job's
EXCLUDE=benchmark/... or a user's), returning any path that exists, or is not under benchmark/, unchanged. A name the
index does not know stops, as does an indexed file that is missing (no silent default). A tree without
benchmark/index.json is a flat tree (the layout before 2026-11-29: old commits extracted by the tests, test fixtures):
every file is at benchmark/<name>. `uv run cuneiform-benchmark-file NAME` prints a file's current path."""
from __future__ import annotations

import functools
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any
from cuneiform.paths.data_root import REPO, data_of
from cuneiform.paths.script_modules import module_file     # the moves ledger: stdlib only, as data_root

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

StrPath = str | os.PathLike[str]               # a checkout or runs root, as callers hand it

ROOT = REPO
CARDS = "notebook/ideas"
CLOSED = "notebook/ideas/closed"
CLOSED_STATUSES = ("done", "killed")
JOBS = "jobs"
JOB_SPECS = "jobs/specs"                        # a job is its spec, jobs/specs/<name>.py (IDEAS I-525); never moved
JOB_DATA = "jobs/data"                          # the data files jobs read (pins, lists), their one home; never moved
# a job by its spec (jobs/specs/<name>.py: its name is the spec's stem), or, written before IDEAS I-525, by its old
# wrapper's name (jobs/<yyyy-mm-dd>_<topic>.sh, the name its runs, logs and verdicts keep): its spec is the one its
# wrapper ran, read from the wrapper at JOB_SCRIPTS_AT (job_spec_rel; a topic need not name its spec)
SPEC_JOB = re.compile(r"jobs/specs/([A-Za-z_]\w*)\.py")
WRAPPER_JOB = re.compile(r"jobs/(\d{4}-\d{2}-\d{2}_[\w.+-]+)\.sh")
# the one command a wrapper ran (the standard wrapper of IDEAS I-369 to I-525): its spec with the wrapper's name and
# arguments, nothing else; a bash job, or a wrapper that added arguments (--base), is no plain spec run
WRAPPER_RUN = re.compile(r'cd "\$\(git -C "\$\(dirname "\$0"\)" rev-parse --show-toplevel\)" && uv run python -m '
                         r'cuneiform\.jobs (jobs/specs/[A-Za-z_]\w*\.py) --job "\$\(basename "\$0" \.sh\)" "\$@"')
# the job scripts written before IDEAS I-525 (bash jobs, and the wrappers that ran a spec) were deleted from the tree:
# git holds them at this commit, the parent of the commit that deleted them (in jobs/, jobs/active/ or
# jobs/archive/<yyyy-mm>/); documents cite them as <commit>:<path>, and the registry reads them there (job_scripts)
JOB_SCRIPTS_AT = "9d6b42b6f3"
RUNS = "runs"
RUN_FOLDERS = ("record", "active", "archive")   # runs/record/, runs/active/, runs/archive/<yyyy-mm>/ (IDEAS I-369)
RUNS_ARCHIVE = "runs/archive"                   # everything else, by month
OLD_RUN_ARCHIVE = "_archive"                    # I-352's runs/_archive/: read by the resolvers, folded into archive/
LEDGER = "ARCHIVE.jsonl"                        # runs/ARCHIVE.jsonl: one line per run moved (archive.py --restore)
RUNS_LEDGER = "runs/ARCHIVE.jsonl"              # tracked (runs/archive/ is ignored): the manifest of every runs move
RUNS_HOLDS = "runs/HOLD.json"                   # {run: why}: runs archive.py --restore brought back, held out of it
# what makes a folder a run's home rather than a stub (run_places): one of the files a run is written with; a folder
# without any (left by a checkout or pull that moved the run's tracked files, around its ignored caches) never
# shadows the run filed elsewhere
RUN_HOME_FILES = ("about.json", "summary.json", "config.json", "preds.parquet")
# the files kept at the top of runs/ (rule 4: each with its reason)
RUNS_TOP_FILES = {"README.md": "the runs index, generated (scripts/docs/build_runs_index.py)",
                  "README_template.md": "the runs index's hand-written source",
                  "renames_2026-11-23.json": "the 2026-11-23 model renaming, read by the registry (registry.RENAMES)",
                  "ARCHIVE.jsonl": "the manifest of every runs move (cuneiform.archiving.moves.ledger; IDEAS I-489)",
                  "HOLD.json": "the runs a restore holds out of the archive, each with its reason (IDEAS I-489)"}
LOGS = "logs"
LOGS_ARCHIVE = "logs/archive"
SCRIPTS = "scripts"
SCRIPTS_ARCHIVE = "scripts/archive"
SCRIPT_KEEP = ("attic", "archive")              # scripts/ folders that are no candidates (both still name scripts)
DAYS = {"runs": 3, "logs": 7}        # untouched this long before a move (runs: I-287's 3 days)
AREAS = ("cards", "benchmark", "scripts", "runs", "logs")
# the runner's own files in logs/ (scripts/docs/runner.py): never archived
RUNNER_LOGS = re.compile(r"^(runner\b.*|ALERT|.*\.lock|.*\.jsonl)$")
# generated from other files: they name everything they index, so they never count as naming anything
GENERATED = ("notebook/IDEAS.md", "notebook/FINDINGS.md", "notebook/LITERATURE.md", "runs/README.md",
             "benchmark/INDEX.md")
# declared exceptions: repo path -> why it stays although its rule would move it (rule 4: explicit, with a reason)
EXEMPT: dict[str, str] = {}


# ---- resolvers (stable name -> where it lives now) --------------------------------------------------------------------
def committable(paths: Iterable[Path]) -> list[Path]:
    """PATHS a commit can carry, in their order: tracked, or untracked and not ignored. What a generated doc reads from
    a listing (scripts/docs/build_*.py: the cards, findings, literature, scripts, benchmark files), so a checkout
    builds what a clone does (rule 4, IDEAS I-489): a local `*.local.md` note, a log in benchmark/ or a file in an
    ignored folder (runs/archive/ untracked) is no source. Asked of the git checkout that holds the paths' common
    folder; outside any (the pre-commit hook's export of the staged sources) every path counts. `git check-ignore -z
    --stdin`, NUL-separated bytes both ways (a text-mode list became CRLF on Windows: moves.git_ignored); a tracked
    file is never reported ignored."""
    ps = list(paths)
    if not ps:
        return ps
    folders = {d: d.resolve() for d in {p.parent for p in ps}}     # once a folder (slow on Windows: ~530 cards a build)
    real = [folders[p.parent] / p.name for p in ps]
    base = Path(os.path.commonpath([str(p) for p in real]))
    r = _checkout_of(base if base.is_dir() else base.parent)
    if r is None:
        return ps
    rel = [p.relative_to(r).as_posix() for p in real]
    ignored = _ignored(r, tuple(rel))
    return [p for p, q in zip(ps, rel, strict=True) if q not in ignored]


@functools.cache
def _checkout_of(folder: Path) -> Path | None:
    """The top of the git checkout holding FOLDER, or None outside any (once per folder and process)."""
    top = subprocess.run(["git", "-C", str(folder), "rev-parse", "--show-toplevel"], capture_output=True, check=False)
    if top.returncode:
        if b"not a git repository" in top.stderr:
            return None
        raise RuntimeError(f"git rev-parse (in {folder}): exit {top.returncode}: "
                           f"{top.stderr.decode('utf-8', 'replace')[:300]}")
    return Path(top.stdout.decode("utf-8").strip()).resolve()


@functools.cache
def _ignored(top: Path, rel: tuple[str, ...]) -> frozenset[str]:
    """The REL paths (under the checkout TOP) git ignores and does not track (once per list and process)."""
    out = subprocess.run(["git", "-C", str(top), "check-ignore", "-z", "--stdin"], input="".join(
        f"{q}\0" for q in rel).encode("utf-8"), capture_output=True, check=False)
    if out.returncode > 1:
        raise RuntimeError(f"git check-ignore (in {top}): exit {out.returncode}: "
                           f"{out.stderr.decode('utf-8', 'replace')[:300]}")
    return frozenset(out.stdout.decode("utf-8").split("\0")) - {""}


def root_of(root: StrPath | None) -> Path:
    return Path(root) if root not in (None, "") else ROOT


def card_path(iid: str, root: StrPath | None = None) -> Path:
    """The card file of I-NNN: notebook/ideas/I-NNN.md, else notebook/ideas/closed/I-NNN.md; the first when neither
    exists (a new card is written there)."""
    r = root_of(root)
    top, closed = r / CARDS / f"{iid}.md", r / CLOSED / f"{iid}.md"
    return closed if not top.is_file() and closed.is_file() else top


def card_files(root: StrPath | None = None) -> list[Path]:
    """Every card file, open and closed, by id."""
    r = root_of(root)
    return sorted([*(r / CARDS).glob("I-*.md"), *(r / CLOSED).glob("I-*.md")], key=lambda p: p.name)


def card_rel(path: Path, root: StrPath | None = None) -> str:
    """A card file's path below notebook/ideas/ ("I-001.md" or "closed/I-001.md"): what links from notebook/ use."""
    return Path(path).relative_to(root_of(root) / CARDS).as_posix()


def front_status(text: str) -> str | None:
    m = re.search(r"^status:\s*(\S+)", text.split("\n---", 1)[0], re.M)
    return m.group(1).strip('"') if m else None


def card_status(iid: str, root: StrPath | None = None) -> str | None:
    """A card's front-matter status (None: no card)."""
    p = card_path(iid, root)
    return front_status(p.read_text(encoding="utf-8")) if p.is_file() else None


def job_name(job: str | Path) -> str:
    """A job's name (its runs, its log logs/<name>.log, its verdict logs/<name>.verdict.json, pueue's label): the
    stem of the path QUEUE.md names it by (SPEC_JOB, WRAPPER_JOB)."""
    return Path(str(job).replace("\\", "/")).stem


def job_spec_rel(job: str | Path, root: StrPath | None = None) -> str:
    """The spec a job runs, as a repo path: the job itself (jobs/specs/<name>.py), or, for a job named by its old
    wrapper (WRAPPER_JOB), the spec that wrapper ran (its file, while it is kept for a queued line, else its text at
    JOB_SCRIPTS_AT in ROOT's git: job_scripts, so a build outside git still resolves the queued lines). Anything
    else stops (ValueError): not a job, a wrapper git does not hold at JOB_SCRIPTS_AT, a bash job (it no longer runs),
    or a wrapper whose command was more than its spec (WRAPPER_RUN): queue its spec instead."""
    s = str(job).replace("\\", "/").removeprefix("./")
    if SPEC_JOB.fullmatch(s):
        return s
    if not WRAPPER_JOB.fullmatch(s):
        raise ValueError(f"{job}: not a job (jobs/specs/<name>.py, or a job written before I-525 by its wrapper's "
                         f"name jobs/<yyyy-mm-dd>_<topic>.sh)")
    kept = root_of(root) / s                       # a wrapper still in the tree (its line still queued) reads from disk
    old = (s, kept.read_text(encoding="utf-8")) if kept.is_file() else job_scripts(root).get(s)
    if old is None:
        raise ValueError(f"{job}: no job script of that name at {JOB_SCRIPTS_AT} (the job scripts written before "
                         f"I-525): queue a spec, jobs/specs/<name>.py")
    code = [ln for ln in old[1].splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    m = WRAPPER_RUN.fullmatch(code[0].strip()) if len(code) == 1 else None
    if m is None:
        raise ValueError(f"{job}: {JOB_SCRIPTS_AT}:{old[0]} is a bash job or a wrapper that ran more than its spec: "
                         f"it no longer runs; queue a spec, jobs/specs/<name>.py")
    return m.group(1)


def job_spec(job: str | Path, root: StrPath | None = None) -> Path:
    """job_spec_rel under the checkout ROOT (it may not exist: callers check)."""
    return root_of(root) / job_spec_rel(job, root)


def job_scripts(root: StrPath | None = None) -> dict[str, tuple[str, str]]:
    """{stable path jobs/<name>.sh: (its path at JOB_SCRIPTS_AT, its text)} for every job script written before IDEAS
    I-525 (the bash jobs and the wrappers), read from git at JOB_SCRIPTS_AT (two git calls, once per repository): what
    the registry reads of a job (its traced env, the models it trains). A tree outside any git checkout (a test's) has
    none; a checkout whose git lacks that commit stops."""
    top = _checkout_of(Path(root_of(root)).resolve())
    return {} if top is None else _job_scripts(str(top))


@functools.cache
def _job_scripts(root: str) -> dict[str, tuple[str, str]]:
    paths = [p for p in git(Path(root), "ls-tree", "-r", "--name-only", JOB_SCRIPTS_AT, "--", JOBS).splitlines()
             if p.endswith(".sh")]
    r = subprocess.run(["git", "-C", root, "cat-file", "--batch"], input="".join(
        f"{JOB_SCRIPTS_AT}:{p}\n" for p in paths).encode("utf-8"), capture_output=True, check=True)
    out, buf = {}, r.stdout
    for p in paths:
        head, _, buf = buf.partition(b"\n")
        size = int(head.split()[2])
        out[f"{JOBS}/{Path(p).name}"] = (p, buf[:size].decode("utf-8", errors="replace"))
        buf = buf[size + 1:]
    return out


# ---- runs: runs/record/, runs/active/, runs/archive/<yyyy-mm>/ (IDEAS I-369) ------------------------------------------
_RUN_HITS: dict[tuple[str, str], Path] = {}      # (runs root, name) -> where it was found (checked again on each hit)


def runs_root(root: StrPath | None = None) -> Path:
    """The checkout's runs/ (the folder that holds record/, active/ and archive/)."""
    return root_of(root) / RUNS


def _runs_base(root: StrPath | None = None, runs: StrPath | None = None) -> Path:
    return Path(runs) if runs is not None else runs_root(root)


def run_places(name: str, root: StrPath | None = None, runs: StrPath | None = None) -> list[Path]:
    """Every place NAME sits under the runs root (RUNS, default the checkout's runs/), in the resolver's order: record/,
    active/, the root itself (a run not filed yet, a fixture, a home of the portable reader), archive/<yyyy-mm>/
    (newest month first), the old runs/_archive/; a stub (is_run_home: no file of the run) after every home. More
    than one is a fault the archive pass reports."""
    base = _runs_base(root, runs)
    if name in RUN_FOLDERS or not name or "/" in name or "\\" in name:
        raise ValueError(f"{name!r} is no run name (a run is one folder name, not {', '.join(RUN_FOLDERS)})")
    out = [p for p in (base / "record" / name, base / "active" / name, base / name) if p.exists()]
    arch = base / "archive"
    if arch.is_dir():
        out += [m / name for m in sorted((d for d in arch.iterdir() if d.is_dir()), reverse=True)
                if (m / name).exists()]
    if (base / OLD_RUN_ARCHIVE / name).exists():
        out.append(base / OLD_RUN_ARCHIVE / name)
    if len(out) > 1:                                # a stub never comes before the run's home (stable otherwise)
        out.sort(key=lambda p: not is_run_home(p))
    return out


def is_run_home(p: Path) -> bool:
    """Whether P (a place of run_places) holds the run: a loose file (a run's log), or a folder with one of
    RUN_HOME_FILES. A folder without any is a stub (a checkout or pull moved the run's tracked files to the
    archive and left the folder around its ignored caches, or an empty one): it never shadows the run filed
    elsewhere, so a citation by the run's flat name (runs/<name>/summary.json) resolves wherever the run lives."""
    return p.is_file() or any((p / f).is_file() for f in RUN_HOME_FILES)


def find_run(name: str, root: StrPath | None = None, runs: StrPath | None = None) -> Path | None:
    """NAME's folder (or file: a run's log beside it) under the runs root wherever it sits (run_places' first), or
    None."""
    key = (str(_runs_base(root, runs)), name)
    hit = _RUN_HITS.get(key)
    if hit is not None and is_run_home(hit):          # a hit that became a stub (a pull, a move) is looked up again
        return hit
    places = run_places(name, root, runs)
    if not places:
        _RUN_HITS.pop(key, None)
        return None
    _RUN_HITS[key] = places[0]
    return places[0]


def live_run(d: Path) -> Path | None:
    """D, a run folder a listing (run_dirs) returned, as it is now: D itself, else where its name resolves now under
    the same runs root (the archive pass moved it meanwhile: one rename, so it is whole at one place or the other),
    said on stderr; None when it is gone from every place (said too). A reader of a listing never skips a run
    silently (IDEAS I-489). A folder that is now a stub (is_run_home) counts as moved."""
    if is_run_home(d):
        return d
    up = d.parent
    base = (up.parent if up.name in ("record", "active") else up.parent.parent if up.parent.name == "archive"
            else up.parent if up.name == OLD_RUN_ARCHIVE else up)
    now = find_run(d.name, runs=base)
    if now == d:                                        # still its only place (a run being written): as it is
        return d
    print(f"[runs: {d.name} moved while it was read: {d} -> {now or 'nowhere (gone)'}]", file=sys.stderr, flush=True)
    return now


def live_run_dirs(root: StrPath | None = None, runs: StrPath | None = None) -> Iterator[Path]:
    """run_dirs, each folder checked as it is reached (live_run): a run the archive pass moved after the listing is
    read where it went, said on stderr; one gone from every place is said and left out. For the readers that count
    every run (the runs holding a tablet, the reads of each set, the tablets ever read, the registry's tables)."""
    for d in run_dirs(root, runs):
        if (now := live_run(d)) is not None:
            yield now


def run_dir(name: str, root: StrPath | None = None, runs: StrPath | None = None) -> Path:
    """A run's folder by its name, wherever it sits (find_run). A name found nowhere is a new run: in a checkout's
    runs/ (the default, or RUNS when it is the checkout's) runs/active/<name>, where every new run is written (the
    archive pass files it later); under another runs root RUNS (a portable home, a test's folder: no archive files
    them) RUNS/<name>. A name with a path below it (`x/summary.json`) resolves its first part."""
    s = str(name).replace("\\", "/")
    head, _, below = s.partition("/")
    d = find_run(head, root, runs)
    if d is None:
        base = _runs_base(root, runs)
        layered = runs is None or os.path.normcase(os.path.abspath(base)) == os.path.normcase(
            os.path.abspath(runs_root(root)))
        d = base / "active" / head if layered else base / head
    return d / below if below else d


def stable_path(rel: str) -> str:
    """A repo path under runs/ or logs/ by its stable name, whatever folder the archive filed it in:
    runs/{record,active,archive/<yyyy-mm>,_archive}/<name>/... -> runs/<name>/..., logs/archive/<yyyy-mm>/<f> ->
    logs/<f> (log_file). What records (lineage, findings, the runner)
    keep; resolve() finds it again."""
    parts = str(rel).replace("\\", "/").split("/")
    if len(parts) >= 3 and parts[0] == RUNS and parts[1] in ("record", "active", OLD_RUN_ARCHIVE):
        return "/".join([RUNS, *parts[2:]])
    if len(parts) >= 4 and parts[0] in (RUNS, LOGS) and parts[1] == "archive":
        return "/".join([parts[0], *parts[3:]])
    return "/".join(parts)


def run_rel(name: str, root: StrPath | None = None) -> str:
    """run_dir as a path relative to the checkout (runs/active/<name>, ...)."""
    return run_dir(name, root).relative_to(root_of(root)).as_posix()


def run_dirs(root: StrPath | None = None, runs: StrPath | None = None, files: bool = False) -> list[Path]:
    """Every run under the runs root, wherever it sits, one per name (run_places' order), sorted by name: the folders
    (FILES: also the loose files beside them, a run's log). The layout's own folders and the files kept at the top
    (RUNS_TOP_FILES) are not runs. What must count every run ever read (the test-once accounts, the leakage guards,
    the set builders) reads this; a routine scan reads current_run_dirs."""
    return _run_dirs(_runs_base(root, runs), files)


def current_run_dirs(root: StrPath | None = None, runs: StrPath | None = None, files: bool = False) -> list[Path]:
    """run_dirs without the archive (runs/archive/<yyyy-mm>/, runs/_archive/): the runs of record, the active ones and
    those not filed yet. What the routine scans read (the registry's tables, the viewer's run list,
    the tests over every run: IDEAS I-489); an archived run is still found by its name (find_run). Chosen as run_dirs
    chooses, then the archived ones left out: a stub in active/ of a run filed in the archive is no current run."""
    base = _runs_base(root, runs)
    archives = {base / "archive", base / OLD_RUN_ARCHIVE}     # the paths _run_dirs builds from BASE, compared as built
    return [p for p in _run_dirs(base, files) if p.parent not in archives and p.parent.parent not in archives]


def _run_dirs(base: Path, files: bool) -> list[Path]:
    out: dict[str, Path] = {}
    order = [base / OLD_RUN_ARCHIVE]
    arch = base / "archive"
    if arch.is_dir():
        order += sorted(d for d in arch.iterdir() if d.is_dir())
    order += [base, base / "active", base / "record"]
    for folder in order:                              # later folders win: record/ over active/ over the top ...
        try:
            entries = list(os.scandir(folder))
        except (FileNotFoundError, NotADirectoryError):
            continue
        for e in entries:
            if e.name == LEDGER or (folder == base and (e.name in RUN_FOLDERS or e.name == OLD_RUN_ARCHIVE
                                                        or e.name in RUNS_TOP_FILES)):
                continue
            if e.is_dir() or (files and e.is_file()):
                p = Path(e.path)
                if e.name in out and not is_run_home(p) and is_run_home(out[e.name]):
                    continue                          # a stub never shadows the run's home (run_places' order)
                out[e.name] = p
    return [out[k] for k in sorted(out)]


def log_file(name: str, root: StrPath | None = None) -> Path:
    """A log by its name below logs/ ("x.log", "logs/x.log"): logs/<name>, else logs/archive/<yyyy-mm>/<name>; the
    first when neither exists."""
    r = root_of(root)
    name = str(name).replace("\\", "/").removeprefix("logs/")
    top = r / LOGS / name
    if top.exists() or "/" in name:
        return top
    hits = sorted((r / LOGS_ARCHIVE).glob(f"*/{name}"))
    return hits[0] if hits else top


def log_files(root: StrPath | None = None, pattern: str = "*.log") -> list[Path]:
    """The logs directly in logs/ and in logs/archive/<yyyy-mm>/ matching PATTERN; one per name (the current one
    when a name is in both), sorted by name."""
    r = root_of(root)
    out: dict[str, Path] = {}
    for p in sorted((r / LOGS_ARCHIVE).glob(f"*/{pattern}")):
        out.setdefault(p.name, p)
    for p in sorted((r / LOGS).glob(pattern)):
        out[p.name] = p
    return [out[k] for k in sorted(out)]


def script_file(rel: str | Path, root: StrPath | None = None) -> Path:
    """A script by its path (scripts/<folder>/<name>): itself, else scripts/archive/<folder>/<name>, else, for a script
    whose logic moved into the package, the module that runs in its place (the moves ledger,
    cuneiform.paths.script_modules.BY_PATH; IDEAS I-719)."""
    r = root_of(root)
    s = str(rel).replace("\\", "/")
    p = r / s
    if p.exists() or not s.startswith(SCRIPTS + "/"):
        return p
    arch = r / SCRIPTS_ARCHIVE / s[len(SCRIPTS) + 1:]
    if arch.exists():
        return arch
    mod = module_file(s)
    return r / mod if mod is not None else p


def resolve(path: str | Path, root: StrPath | None = None) -> Path:
    """Any recorded repo path at its current place (an existing path is returned as it is; a path the archive never
    moves comes back unchanged)."""
    r = root_of(root)
    q = Path(path)
    if q.is_absolute():
        try:
            q = q.relative_to(r)
        except ValueError:
            return q
    s = q.as_posix().removeprefix("./")
    if (r / s).exists():
        return r / s
    head, _, rest = s.partition("/")
    if head == "benchmark":
        # a location the archive has since left (benchmark/records/x_v1.json): by its stable name (IDEAS I-568)
        left = re.fullmatch(rf"(?:{'|'.join([*BENCHMARK_ROLES.values(), BENCHMARK_ARCHIVE])})/([^/]+)", rest)
        try:
            return benchmark_path(left.group(1) if left else s, r)
        except (KeyError, FileNotFoundError, ValueError):
            return r / s
    if head == RUNS and rest:
        name, _, below = rest.partition("/")
        if name in RUN_FOLDERS or name == OLD_RUN_ARCHIVE or name in RUNS_TOP_FILES:
            if name == "archive" and "/" in below:          # runs/archive/<yyyy-mm>/<name>/...: by its name
                return run_dir(below.split("/", 1)[1], r)
            if name in ("record", "active", OLD_RUN_ARCHIVE) and below:
                return run_dir(below, r)
            return r / s
        return run_dir(rest, r)                 # found where it sits; a new run: runs/active/<name>
    if head == LOGS and rest:
        return log_file(rest, r)
    if head == JOBS and rest and not rest.endswith(".sh") and not rest.startswith(("specs/", "data/")):
        # a data file jobs read (pins, lists), recorded at jobs/<name> or jobs/{active,archive/<yyyy-mm>}/<name>
        # before IDEAS I-525 filed it in jobs/data/ (a model's EXCLUDE_PIDS, a finding)
        return r / JOB_DATA / rest.rsplit("/", 1)[-1]
    if head == SCRIPTS:
        return script_file(s, r)
    if s.startswith(CARDS + "/") and re.fullmatch(r"I-\d{3}\.md", rest.split("/")[-1]):
        return card_path(rest.split("/")[-1][:-3], r)
    return r / s


# ---- benchmark files by their stable names (IDEAS I-287; see the module doc) ----------------------------------------------
BENCHMARK_INDEX = "index.json"
BENCHMARK_ROLES = {"set": "sets", "guard": "guards", "record": "records", "revision": "revisions", "report": "reports"}
BENCHMARK_ARCHIVE = "archive"                   # superseded versions (cuneiform.archiving.rules.rule_benchmark)
FROZEN_DOCS = ("AGENTS.md",)                    # frozen documents that name benchmark files by their stable path
_INDEX_CACHE: dict[tuple[str, float], dict] = {}


def bench_dir(root: Path | str | None = None) -> Path:
    return Path(root or ROOT) / "benchmark"


def benchmark_index(root: Path | str | None = None) -> dict[str, Any] | None:
    """benchmark/index.json of `root` (default this checkout), read once per file version; None for a flat tree."""
    p = bench_dir(root) / BENCHMARK_INDEX
    try:
        key = (str(p), p.stat().st_mtime)
    except FileNotFoundError:
        return None
    if key not in _INDEX_CACHE:
        d = json.loads(p.read_text(encoding="utf-8"))
        bad = {n: e for n, e in d["files"].items()
               if e.get("role") not in BENCHMARK_ROLES
               or e.get("dir") not in ("", BENCHMARK_ROLES.get(e.get("role")), BENCHMARK_ARCHIVE)}
        if bad:
            raise ValueError(f"{p}: entries with an unknown role or a folder that is not their role's "
                             f"(roles {BENCHMARK_ROLES}): {sorted(bad)[:5]}")
        _INDEX_CACHE[key] = d
    return _INDEX_CACHE[key]


def benchmark_name(name: str | PurePath) -> str:
    """The stable name below benchmark/: "benchmark/x.json", "x.json" and "benchmark\\x.json" all give "x.json"."""
    s = str(name).replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s[len("benchmark/"):] if s.startswith("benchmark/") else s


def benchmark_rel(name: str | PurePath, root: Path | str | None = None) -> str:
    """Where the file of a stable name lives, relative to the checkout ("benchmark/sets/mb_splits_v0.json")."""
    n = benchmark_name(name)
    if not n or PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts:
        raise ValueError(f"not a benchmark file name: {name!r}")
    idx = benchmark_index(root)
    if idx is None:
        return f"benchmark/{n}"
    head = n.split("/", 1)[0]
    if head in BENCHMARK_ROLES.values() or head == BENCHMARK_ARCHIVE:   # already a location (sets/x.json)
        return f"benchmark/{n}"
    e = idx["files"].get(head)
    if e is None:
        raise KeyError(f"benchmark/{n} is not in benchmark/{BENCHMARK_INDEX}: add an entry (role, dir, what) for "
                       f"{head!r} (benchmark/INDEX.md, IDEAS I-287)")
    return f"benchmark/{e['dir']}/{n}" if e["dir"] else f"benchmark/{n}"


def benchmark_path(name: str | PurePath, root: Path | str | None = None, must_exist: bool = True) -> Path:
    """The file of a stable name (see the module doc). must_exist=False for a writer creating it."""
    p = Path(root or ROOT) / benchmark_rel(name, root)
    if must_exist and not p.exists():
        raise FileNotFoundError(f"benchmark file missing: {p} (stable name benchmark/{benchmark_name(name)}; "
                                f"see benchmark/INDEX.md)")
    return p


def benchmark_out(name: str | PurePath, root: Path | str | None = None) -> Path:
    """The file of a stable name for a writer creating or replacing it (benchmark_path(must_exist=False), which readers
    of a file that may be absent use too), called at the write: `benchmark_out(OUT).write_text(...)` for a module's
    OUT = benchmark_path(..., must_exist=False) (an absolute path is taken as it is), never at import. Inside a GPU job
    it is refused (job_output.OutputRefused): benchmark/ is in the job's worktree, not the checkout's, so the file
    would be lost (IDEAS I-488). Writers of benchmark files are CPU steps: tests/jobs/test_job_outputs.py keeps them
    out of jobs."""
    from cuneiform.paths import job_output as JO
    p = Path(name)
    return JO.guard_output(p if p.is_absolute() else benchmark_path(name, root, must_exist=False))


def resolve_argument(p: str | PurePath, root: Path | str | None = None) -> Path:
    """A path argument at its current location: an existing path, or one outside benchmark/, as it is; an old flat
    benchmark path (relative, or absolute under a checkout's benchmark/) through benchmark_path(); a job file or a
    run recorded by its stable path (EXCLUDE_PIDS in a model's meta.json) wherever the archive filed it (resolve,
    IDEAS I-369)."""
    q = Path(p)
    if q.exists():
        return q
    s = str(p).replace("\\", "/")
    head = s.removeprefix("./").split("/", 1)[0]
    if not q.is_absolute() and head in ("jobs", "runs"):
        return resolve(s, root)
    if q.is_absolute():
        b = bench_dir(root).as_posix().rstrip("/") + "/"
        if not s.lower().startswith(b.lower()):
            return q
        s = s[len(b):]
    elif not s.removeprefix("./").startswith("benchmark/"):
        return q
    return benchmark_path(s, root)


def dump_index(d: dict[str, Any]) -> str:
    """benchmark/index.json's text: its three keys, one line per role and per file (as written by hand)."""
    def block(m: dict[str, Any]) -> str:
        return ",\n".join(f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}"
                          for k, v in m.items())
    return "\n".join(["{", f' "about": {json.dumps(d["about"], ensure_ascii=False)},', ' "roles": {',
                      block(d["roles"]), " },", ' "files": {', block(d["files"]), " }", "}"]) + "\n"


NAMED = re.compile(r"benchmark/([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)")
GPU_LINE = re.compile(r"^- I-\d+ (jobs/\S+\.(?:py|sh))")


def named_benchmark_files(text: str) -> set[str]:
    """The stable names a text names as benchmark/<name> (trailing punctuation dropped)."""
    return {m.group(1).rstrip(".") for m in NAMED.finditer(text)}


def queued_jobs(root: Path | str | None = None) -> list[str]:
    """The GPU jobs of notebook/QUEUE.md, in order."""
    q = Path(root or ROOT) / "notebook" / "QUEUE.md"
    if not q.is_file():
        raise FileNotFoundError(f"{q} missing")
    out, gpu = [], False
    for ln in q.read_text(encoding="utf-8").splitlines():
        if ln.startswith("## "):
            gpu = ln.startswith("## GPU")
        elif gpu and (m := GPU_LINE.match(ln)):
            out.append(m.group(1))
    return out


def benchmark_holders(idx: dict[str, Any], root: Path | str | None = None,
                      extra_jobs: Iterable[str] = ()) -> dict[str, list[str]]:
    """{file held at the top: the queued GPU jobs (and EXTRA_JOBS: open runs) and frozen documents that name it by its
    stable path}. A held file that nothing names can move to its role folder (the archive pass does it)."""
    r = Path(root or ROOT)
    held = {n for n, e in idx["files"].items() if not e["dir"]}
    jobs = list(dict.fromkeys([*queued_jobs(r), *extra_jobs]))
    out: dict[str, list[str]] = {n: [] for n in held}
    for label in [*jobs, *FROZEN_DOCS]:      # a job's text is its spec's (IDEAS I-525)
        p = job_spec(label, r) if label.startswith("jobs/") else r / label
        if not p.is_file() and label.startswith("jobs/"):
            raise FileNotFoundError(f"{label}: a queued job or an open run's, but its spec {job_spec_rel(label, r)} is missing")
        if not p.is_file():
            continue                        # a frozen document this checkout does not have (a test's repository)
        for name in named_benchmark_files(p.read_text(encoding="utf-8", errors="replace")):
            head = name.split("/", 1)[0]
            holder = job_spec_rel(label, r) if label.startswith("jobs/") else label     # a job by its spec (I-525)
            if head in out and holder not in out[head]:
                out[head].append(holder)
    return out


def benchmark_aliases(root: Path | str | None = None) -> dict[str, str]:
    """{stable path: current path} for every file that has left the top of benchmark/ (the recorded alias map)."""
    idx = benchmark_index(root) or {"files": {}}
    return {f"benchmark/{n}": f"benchmark/{e['dir']}/{n}" for n, e in sorted(idx["files"].items()) if e["dir"]}


# ---- repo state -------------------------------------------------------------------------------------------------------
def main_checkout(root: StrPath | None = None) -> Path:
    """The main checkout of ROOT's repository (the parent of its git common dir): ROOT itself unless ROOT is a
    worktree."""
    r = root_of(root)
    return Path(r, git(r, "rev-parse", "--git-common-dir").strip()).resolve().parent


def checkout_path(root: Path | str, p: str | Path) -> Path:
    """A path recorded relative to a checkout ("data/ext/detr_out/x", "runs/r"), under the checkout ROOT: data/...
    under data_of(ROOT), a run wherever the archive filed it (resolve, IDEAS I-369),
    anything else under ROOT (evalsets.repo_path is this for this checkout). A backslash is a separator, and an
    absolute path is returned as it is, as in repo_path."""
    if Path(p).is_absolute() or PureWindowsPath(p).drive:
        return Path(p)
    parts =[x for x in str(p).replace("\\", "/").split("/") if x not in ("", ".")]
    if parts[:1] == ["runs"]:
        return resolve("/".join(parts), root)
    return data_of(root).joinpath(*parts[1:]) if parts[:1] == ["data"] else Path(root).joinpath(*parts)


def git(root: Path, *args: str, check: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", stdin=subprocess.DEVNULL, check=False)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args[:4])}: exit {r.returncode}: {r.stderr.strip()[:300]}")
    return r.stdout


# ---- shell templates and shorthands of run names (I-287) ---------------------------------------------------------------
WILD = re.compile(r"\$\{[^}]*\}|\$[A-Za-z_]\w*|\*|<[^<>]*>")


def pattern(token: str) -> re.Pattern[str]:
    """A run name, or a template of one (shell $P, ${B%.0}, *, or a finding's <set>: any run of name characters),
    matched whole."""
    parts = WILD.split(token)
    body = r"[\w.-]*".join(re.escape(x) for x in parts)
    return re.compile(rf"(?<![\w-]){body}(?![\w-])" if len(parts) == 1 else rf"^{body}$")


def main(argv: list[str] | None = None) -> int:
    """`cuneiform-locate run-dir NAME ... | resolve PATH ...`: where each sits now, as a path relative to the
    checkout (what a shell script uses: a run by its name, wherever it is filed)."""
    import io
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    cmds = {"run-dir": run_rel, "resolve": lambda x: resolve(x).relative_to(ROOT).as_posix()}
    if len(args) < 2 or args[0] not in cmds:
        print(main.__doc__, file=sys.stderr)
        return 2
    # bare "\n" line ends on every platform: Windows text mode writes "\r\n", and Git Bash's `read -r`
    # (and every line of a $(...) but its last) keeps the "\r": `{ read -r dir; read -r log; } < <(... run-dir R
    # R.log)` gave a skip test that never held and a log name ending in "\r" (IDEAS I-359)
    if isinstance(sys.stdout, io.TextIOWrapper):        # a real text stream (what replaces it may not be one)
        sys.stdout.reconfigure(newline="\n")
    for a in args[1:]:
        print(cmds[args[0]](a))
    return 0


def benchmark_file_main(argv: list[str] | None = None) -> int:
    """cuneiform-benchmark-file <stable name> ...: print each file's current path."""
    import sys
    for a in (sys.argv[1:] if argv is None else argv) or ["--help"]:
        if a in ("-h", "--help"):
            print("usage: cuneiform-benchmark-file <stable name> ...   (prints each file's current path)")
            break
        print(benchmark_rel(a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
