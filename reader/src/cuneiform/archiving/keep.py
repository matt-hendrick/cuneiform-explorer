"""Which runs matter, and why (IDEAS I-486, I-489). Two things kept apart (owner, 2026-12-05):

  where a run lives   the archive's runs rule (cuneiform.archiving.rules.run_verdicts): runs/record/ the runs of
                      record (record_runs); runs/active/ the runs in current use, named explicitly by code that runs
                      (library_runs: the library's code; queued and running jobs and their specs; holds: a restore's),
                      the last DAYS["runs"] days, and what those need (run_needs, the lineage); everything else in
                      runs/archive/<yyyy-mm>/, which the pass never moves a run out of (archive.py --restore does). A
                      finding citing a run or a card naming it holds nothing (owner, 2026-12-05): an archived run
                      resolves by its name wherever it lives (repo_files.find_run), a flat runs/<name>/... citation
                      included.
  what is tested      tested_runs: the runs of record and the runs a finding cites (cited_runs), wherever they live,
                      by name. scanned_run_dirs: what the routine
                      scans read (the viewer's run list, rescore_all, regsample, the per-run tests):
                      every run outside the archive, and the tested runs inside it. What counts every run ever read
                      (the registry, set reads, set builders, the leakage tests) reads every run (repo_files.run_dirs).
                      The runs index (cuneiform.build_runs_index) lists the runs git tracks, wherever filed: a
                      generated doc reads tracked files only, so a clone builds the same one.

A run counts as named where tokens() finds it: the archive's naming rule, a word with its dotted parts."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from cuneiform.paths.repo_files import RUNS_HOLDS, StrPath, current_run_dirs, root_of, run_dirs


TOKEN_RE = re.compile(rb"[A-Za-z0-9_][\w.\-]*")
Configs = dict[str, tuple[bytes, dict[str, Any]]]   # {run: (config.json bytes, parsed)}
FINDINGS = "notebook/findings"          # cuneiform.notebook.findings.FDIR (not imported: this module stays light)


def tokens(data: bytes) -> frozenset[str]:
    """The names a text can name: every maximal run of word characters, '.' and '-', and, for a dotted one, every
    run of its dot-separated parts (`a.b.c` names a.b.c, a.b, b.c, a, b and c): a name counts whole where neither a
    word character nor '-' touches it, as I-287's rule had it."""
    out = set()
    for t in set(TOKEN_RE.findall(data)):
        s = t.decode("latin-1").rstrip(".")
        out.add(s)
        if "." in s:
            parts = s.split(".")
            if len(parts) <= 12:
                out.update(".".join(parts[i:j]) for i in range(len(parts)) for j in range(i + 1, len(parts) + 1))
    return frozenset(out)


def record_runs(root: StrPath | None = None) -> dict[str, str]:
    """{run: why it is a run of record}: each set's read of record (cuneiform.records), its README headline row's run
    and the other systems the README reports on the set (the headline numbers)."""
    from cuneiform import records as RC
    out: dict[str, str] = {}
    for code, e in sorted(RC.records(root_of(root)).items()):
        if e.get("run"):
            out.setdefault(e["run"], f"the read of record of {code}")
        h = e.get("headline") or {}
        if h.get("run"):
            out.setdefault(h["run"], f"the README headline run of {code}")
        for a in e.get("also_reported") or []:
            if a.get("run"):
                out.setdefault(a["run"], f"reported beside {code}'s read of record in the README")
    return out


def finding_files(root: StrPath | None = None) -> list[Path]:
    """The files a finding is written in: the F-NNNN.md records (front matter included), the legacy section files
    (NNN.md) and the records copied beside them (records/)."""
    d = root_of(root) / FINDINGS
    return sorted([*d.glob("F-[0-9][0-9][0-9][0-9].md"), *d.glob("[0-9][0-9][0-9].md"),
                   *(p for p in (d / "records").rglob("*") if p.is_file())])


def cited_runs(names: set[str], root: StrPath | None = None) -> dict[str, str]:
    """{run: the first finding file that cites it} for the runs of NAMES a finding names as a word (tokens)."""
    r = root_of(root)
    out: dict[str, str] = {}
    for f in finding_files(r):
        for n in sorted(tokens(f.read_bytes()) & names):
            out.setdefault(n, f"cited by {f.relative_to(r).as_posix()}")
    return out


def tested_runs(names: set[str], root: StrPath | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """(runs of record, runs a finding cites) of NAMES, each {run: why},
    covered by name wherever the run lives (the archive included). A run of record that a finding also cites counts
    in both."""
    return ({n: w for n, w in record_runs(root).items() if n in names}, cited_runs(names, root))


def scanned_run_dirs(root: StrPath | None = None, runs: StrPath | None = None, files: bool = False) -> list[Path]:
    """The runs a routine scan reads, sorted by name: every run outside the archive (current_run_dirs) and the tested
    runs (tested_runs: of record, cited by a finding) wherever they live, the archive included. ROOT is the checkout
    whose findings and records count (default this one); RUNS the runs root (default ROOT's runs/)."""
    current = {p.name: p for p in current_run_dirs(root, runs, files)}
    archived = {p.name: p for p in run_dirs(root, runs, files) if p.name not in current}
    rec, cited = tested_runs(set(archived), root)
    current.update({n: archived[n] for n in set(rec) | set(cited)})
    return [current[n] for n in sorted(current)]


def code_strings(path: Path) -> bytes:
    """The string literals of a Python file that are not docstrings (what its code uses: a run name in REF_PAIRS
    counts, one in a docstring's history does not), joined by newlines; the whole text when it does not parse."""
    import ast
    text = path.read_bytes()
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return text
    docs = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            docs.add(id(body[0].value))
    return "\n".join(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                     and id(n) not in docs).encode("utf-8", "replace")


def library_runs(names: set[str], root: StrPath | None = None) -> dict[str, str]:
    """{run: why} for the runs of NAMES the library's code names in a string (code_strings of src/cuneiform/**.py:
    power.REF_PAIRS, which every queued job's power check reads, and the like)."""
    r = root_of(root)
    out: dict[str, str] = {}
    for f in sorted((r / "src" / "cuneiform").rglob("*.py")):
        for n in sorted(tokens(code_strings(f)) & names):
            out.setdefault(n, f"the library names it ({f.relative_to(r).as_posix()})")
    return out


def holds(root: Path) -> dict[str, str]:
    """{run: why} of runs/HOLD.json: the runs archive.py --restore brought back, each held out of the archive with the
    reason given (rule 4: an explicit exception; none without the file). A file that does not parse stops."""
    p = root / RUNS_HOLDS
    if not p.is_file():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or not all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in d.items()):
        raise ValueError(f"{RUNS_HOLDS}: not a {{run: reason}} object with a reason for each run")
    return {str(n): str(w) for n, w in d.items()}


def run_configs(entries: list[Path]) -> Configs:
    """{run: (its config.json bytes, parsed)} of each run folder of ENTRIES that has one (a config that does not
    parse counts by its bytes only)."""
    out = {}
    for p in entries:
        f = p / "config.json"
        if p.is_dir() and f.is_file():
            b = f.read_bytes()
            try:
                c = json.loads(b)
            except ValueError:
                c = {}
            out[p.name] = (b, c if isinstance(c, dict) else {})
    return out


def model_name(c: dict[str, Any]) -> str | None:
    m = c.get("model")
    return Path(m).name if isinstance(m, str) and m else None


# the kind of each reason a runs verdict gives (the dry run's counts: archive.py --runs-report), by how its text
# starts: the texts are written here, in keep.py and in rule_runs, so this table sits beside them
RUN_WHY_KINDS = (("of record", ("the read of record", "the README headline run", "reported beside")),
                 ("named by a queued or running job", ("the queued or running job",)),
                 ("named by the library's code", ("the library names it",)),
                 ("held by a restore", ("held by a restore: ",)),
                 ("needed by a kept run", ("the input of", "the lineage of")),
                 ("made in the last days", ("changed ",)),
                 ("a loose file with its run", ("with its run",)),
                 ("declared exception", ("declared exception",)),
                 ("kept in two places", ("kept in more than one place",)),
                 ("nothing holds it", ("nothing current holds it",)),
                 ("in use but archived (one way: --restore)", ("in the archive, one way: ",)))
ARCHIVED_HELD = "in the archive, one way: "      # an archived run of record or in use: it stays until --restore


def run_why_kind(why: str) -> str:
    """The kind of a runs verdict's reason (RUN_WHY_KINDS); a reason of no kind stops (rule 4: the table is kept
    whole)."""
    for kind, starts in RUN_WHY_KINDS:
        if why.startswith(starts):
            return kind
    raise ValueError(f"a runs verdict of no kind in RUN_WHY_KINDS: {why!r}")


def run_needs(run: str, names: set[str], cfgs: Configs) -> tuple[list[str], str | None]:
    """(the runs of NAMES its config.json names anywhere (source_run, a control, a pseudo-label source...), the model
    it read (config.json model, by name)) of RUN."""
    if run not in cfgs:
        return [], None
    b, c = cfgs[run]
    return sorted((tokens(b) & names) - {run}), model_name(c)
