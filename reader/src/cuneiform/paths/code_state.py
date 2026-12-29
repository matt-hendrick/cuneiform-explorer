"""The state of the code a record was made from (IDEAS I-393): its commit, whether the checkout held uncommitted
changes to the code, and a hash of those changes.

A record (a read's config.json, a model's meta.json, a job's verdict) names the commit it was made at; without this
a read or a training run from uncommitted code looked committed (I-386 found runs stamped with a commit their code
was not yet in). state() is the one helper: cuneiform.ondisk's RunConfig, ModelMeta and LibraryVerdict writers stamp
it into every record they write (stamped(); a writer that knows better, such as train_face.py reading its code
before training starts, passes its own), so no writer has to remember it. A record built from another one (a splice
or a re-orientation copies its base run's config.json) keeps the state it copied under INHERITED: its own code and
the code that made its base both count.

  {"commit": HEAD (full SHA-1), "dirty": whether CODE_DIRS hold changes against HEAD (tracked edits, or untracked
   files not ignored), "diff_sha1": SHA-1 of those changes (the binary diff against HEAD, then each untracked file's
   path and bytes; None when clean), "changed": the paths (at most MAX_LISTED)}

Outside a git checkout (a portable release) or when git fails, the state is unknown, said so:
{"commit": None, "dirty": None, "diff_sha1": None, "changed": None, "unknown": "<why>"}; never a guess.

unreproducible(record) says why a record cannot be reproduced from a commit: dirty True, its own or an inherited one
(INHERITED, or an "inputs" entry's code_state: combine_reads.py). A record written before
I-393 (no "code_state") or with an unknown state is not called dirty (nothing says it was): reg.py diff and the job
library report it and go on. A dirty one stops them unless declared: in DECLARED (one list for every job and diff),
or by reg.py diff --allow dirty."""
from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from cuneiform.paths import data_root, portable_source
from cuneiform.paths.data_root import REPO

ALLOW = "dirty"                                 # reg.py diff --allow dirty: a declared model from uncommitted code
FIELD = "code_state"
CODE_DIRS = ("src", "scripts", "studies", "jobs", "benchmark", "pyproject.toml", "uv.lock")   # the code and its inputs (jobrun too; studies/: IDEAS I-719)
INHERITED = "code_state_inherited"              # the states of the records this one was built from (a copied base)
MAX_LISTED = 50
# {model or run name: reason}: records made from uncommitted code that the jobs and reg.py diff may use all the same,
# each a reviewed decision with its reason (rule 4: an exception is explicit and gives its reason). Empty: none yet.
DECLARED: dict[str, str] = {}


def _git(root: Path, *args: str) -> bytes:
    r = subprocess.run(["git", "-C", str(root), "--no-optional-locks", *args], capture_output=True, timeout=120,
                       stdin=subprocess.DEVNULL, check=False)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args[:2])}: exit {r.returncode}: "
                           f"{r.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return r.stdout


class CommitUnknown(RuntimeError):
    """HEAD's commit could not be read (no git, not a checkout, git failed): the message says why, in git's words."""


def _portable(root: Path) -> dict[str, Any] | None:
    """Require an installed portable home for archive identity. Read guards remain independent."""
    if (REPO / ".git").exists() or not root.resolve().is_relative_to(REPO):
        return None

    if not (REPO / portable_source.MANIFEST).is_file():
        return None
    if not data_root.is_portable_home(data_root.data_dir()):
        raise CommitUnknown("portable source identity is only available to a portable read")
    try:
        return portable_source.verify(REPO)
    except (OSError, ValueError) as exc:
        raise CommitUnknown(f"cannot verify portable source: {exc}") from exc


def commit(root: Path | str | None = None, short: bool = True) -> str:
    """HEAD's commit of the checkout ROOT (default: the checkout this module is in): git's short form (rev-parse
    --short, what the scripts' records have always held) or the full SHA-1. The one way a script records the commit
    its code ran at (I-446: seven scripts recorded `git rev-parse` output "or None" without checking the call, so a
    failed call recorded no commit and said nothing). Raises CommitUnknown with git's reason when there is none:
    the script stops (rule 4), or, where stopping would lose finished work, records the reason in its place."""
    root = Path(root) if root is not None else REPO
    source = _portable(root)
    if source is not None:
        return str(source["commit"])[:12] if short else str(source["commit"])
    try:
        out = _git(root, "rev-parse", *(("--short",) if short else ()), "--verify", "HEAD").decode().strip()
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        raise CommitUnknown(f"no commit for the code at {root}: {str(e)[:300]}") from None
    if not out:
        raise CommitUnknown(f"no commit for the code at {root}: git rev-parse printed nothing")
    return out


def state(root: Path | str | None = None) -> dict[str, Any]:
    """The code state of the checkout ROOT (default: the checkout this module is in): git_state. The name the writers
    call (tests/conftest.py holds it to one clean state in the test process, so a record a test writes does not
    depend on whether the checkout running the tests is clean)."""
    return _portable(Path(root) if root is not None else REPO) or git_state(root)


def git_state(root: Path | str | None = None) -> dict[str, Any]:
    """The code state of the checkout ROOT (default: the checkout this module is in), as the module docstring says."""
    root = Path(root) if root is not None else REPO
    try:
        commit = _git(root, "rev-parse", "--verify", "HEAD").decode().strip()
        diff = _git(root, "diff", "--binary", "HEAD", "--", *CODE_DIRS)
        changed = [ln for ln in _git(root, "diff", "--name-only", "HEAD", "--", *CODE_DIRS).decode(
            "utf-8", "replace").splitlines() if ln.strip()]
        untracked = [ln for ln in _git(root, "ls-files", "--others", "--exclude-standard", "--", *CODE_DIRS).decode(
            "utf-8", "replace").splitlines() if ln.strip()]
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        return {"commit": None, "dirty": None, "diff_sha1": None, "changed": None, "unknown": str(e)[:300]}
    dirty = bool(diff or untracked)
    h = None
    if dirty:
        sha = hashlib.sha1(diff)
        for f in sorted(untracked):
            sha.update(f"\0untracked {f}\0".encode())
            p = root / f
            sha.update(p.read_bytes() if p.is_file() else b"")
        h = sha.hexdigest()
    listed = sorted(changed) + [f"{f} (untracked)" for f in sorted(untracked)]
    return {"commit": commit, "dirty": dirty, "diff_sha1": h, "changed": listed[:MAX_LISTED]
            + ([f"... {len(listed) - MAX_LISTED} more"] if len(listed) > MAX_LISTED else [])}


def stamped(data: Mapping[str, Any], own: Mapping[str, Any] | None = None, root: Path | str | None = None
            ) -> dict[str, Any]:
    """DATA as written: FIELD is OWN (the writer's state, read when its work began) or state() now. A FIELD that DATA
    already holds and that differs (a state copied from the record this one was built from) moves to INHERITED."""
    out = dict(data)
    prior = out.pop(FIELD, None)
    out[FIELD] = dict(own) if own is not None else state(root)
    if isinstance(prior, Mapping) and dict(prior) != out[FIELD] and prior not in out.get(INHERITED, []):
        out[INHERITED] = [*out.get(INHERITED, []), dict(prior)]
    return out


def _dirty(cs: object) -> str | None:
    if not isinstance(cs, Mapping) or cs.get("dirty") is not True:
        return None
    ch = cs.get("changed") or []
    return (f"made from uncommitted code at {str(cs.get('commit'))[:10]} (diff SHA-1 {str(cs.get('diff_sha1'))[:10]}; "
            f"{len(ch)} changed: {', '.join(ch[:4])}{' ...' if len(ch) > 4 else ''})")


def unreproducible(record: Mapping[str, Any]) -> str | None:
    """Why the code of RECORD (a config.json, meta.json or verdict, as a dict) cannot be had from its commit: it, or
    a record it was built from (INHERITED, an "inputs" entry's code_state), was made from uncommitted changes. None
    when every state says clean, or when nothing says (no state recorded, or unknown)."""
    why = _dirty(record.get(FIELD))
    if why:
        return why
    for cs in record.get(INHERITED) or []:
        if _dirty(cs):
            return f"built from a record {_dirty(cs)}"
    for inp in record.get("inputs") or []:
        if isinstance(inp, Mapping) and _dirty(inp.get(FIELD)):
            return f"input {inp.get('run')} {_dirty(inp.get(FIELD))}"
    return None


def judged(name: str, record: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """(why a job stops on NAME's RECORD, a note on it): a record made from uncommitted code stops unless DECLARED,
    and a declared one is noted with its reason; (None, None) otherwise."""
    why = unreproducible(record)
    if why is None:
        return None, None
    if name in DECLARED:
        return None, f"{name}: {why}; declared (codestate.DECLARED): {DECLARED[name]}"
    return (f"{name}: {why}: unreproducible; make it again from committed code, or declare it in "
            "codestate.DECLARED with a reason"), None


def check_in_job(ctx: Any, say: Callable[[str], Any], name: str, record: dict[str, Any]) -> dict[str, Any]:
    """The job library's check of a model or read it uses (judged): SAY the stop (ctx.stop, or ctx.standin for a
    stand-in), ctx.say the note. Returns RECORD, so a flow checks it where it reads it."""
    stop, note = judged(name, record)
    for f, m in ((say, stop), (ctx.say, note)):
        if m:
            f(m)
    return record


def diff_report(out: list[str], records: Mapping[str, Mapping[str, Any]], allowed: bool) -> bool:
    """reg.py diff's code lines (I-393) for the models' meta.json RECORDS ({name: record}), appended to OUT: True (a
    failure) when one was trained from uncommitted code, is not DECLARED and ALLOWED (--allow dirty) is not given;
    an unrecorded or unknown state is reported, not failed."""
    fail = False
    for m, rec in records.items():
        why = unreproducible(rec)
        cs = rec.get(FIELD)
        ok = allowed or m in DECLARED
        if why:
            fail |= not ok
            out.append(f"  {'ok' if ok else 'XX'} code: {m} {why}" + (
                f"   (allowed: {DECLARED.get(m, '--allow dirty')})" if ok
                else "   <- unreproducible: train it again from committed code, declare it, or --allow dirty"))
        elif not isinstance(cs, Mapping) or cs.get("dirty") is None:
            out.append(f"  ?  code: {m}: {described(rec)}   (not failed)")
    return fail


def described(record: Mapping[str, Any]) -> str:
    """One line on RECORD's code state, for a report: clean at a commit, dirty (unreproducible()), or unrecorded."""
    cs = record.get(FIELD)
    if not isinstance(cs, Mapping):
        return "code state unrecorded (written before I-393)"
    if cs.get("dirty") is None:
        return f"code state unknown ({cs.get('unknown')})"
    return unreproducible(record) or f"committed code at {str(cs.get('commit'))[:10]}"
