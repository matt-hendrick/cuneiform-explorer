"""Where the registry's cached parts live and who may delete them (cuneiform.registry.database; IDEAS I-333, I-397).

One cache under a data root serves every checkout that reads that data root: the main checkout, a worktree with
CUNEIFORM_DATA set, a job's worktree. Their logs/, runs/, jobs/ and benchmark/ differ, so:

- a part computed from one of the checkout's own files (not the data root's checkout's file, junctions resolved: a job's
  worktree reaches the checkout's logs/ and runs/ through junctions and shares their parts) is stored apart as
  <part>.co-<tag of the checkout>, its extra naming the checkout (own_part); two checkouts never overwrite each
  other's version of one part (a view reading the other checkout's rows, or each rebuilding it in turn);
- a prune deletes a part outside the caller's own parts only when no checkout has its recorded sources
  (needed_elsewhere): a worktree with no logs/ deleted every traces part of the main checkout, whose reg.py diff then
  stopped on a view over the deleted files (I-397);
- a reader checks the parts it is about to view (parts_sql): PartsGone when one was deleted after it was built or
  found fresh, and Registry.ensure builds the table once more.

Nothing here computes rows: no table's code key depends on this module."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from cuneiform.errors import CuneiformError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

# a part file whose key file is missing is left by a prune this long: a writer writes the key last
KEYLESS_GRACE_S = 3600
OWN_TAG = ".co-"              # <part>.co-<tag>: a part computed from a checkout's own files
OWN_EXTRA = " | checkout "    # ... and its extra names that checkout


class PartsGone(Exception):
    """Cached parts a view is about to read were deleted after they were built or found fresh (another process pruned
    or evicted them). Registry.ensure builds the table once more, which recomputes them."""


def part_file(part: str) -> str:
    """The file name (without suffix) a cached part is stored under: its name with anything but word characters, '.',
    '+' and '-' replaced (one rule for the writer, the freshness check and the prune)."""
    return re.sub(r"[^\w.+-]", "_", part)


def replace_retried(tmp: Path, dst: Path) -> None:
    """os.replace, retried: on Windows a file another process is reading cannot be replaced for a moment."""
    for i in range(20):
        try:
            tmp.replace(dst)
            return
        except PermissionError:
            if i == 19:
                raise
            time.sleep(0.25)


def evict_versions(tdir: Path, keep: Path, bound: int) -> list[Path]:
    """Delete the least recently used code versions of one table's cache (<tdir>/<code>/, by the mtime of its .used
    file, else of the dir) beyond BOUND, never KEEP; a version another process holds open (Windows) is left. Returns
    the dirs deleted."""
    def used(d: Path) -> float:
        u = d / ".used"
        return (u if u.exists() else d).stat().st_mtime
    vers = sorted((d for d in tdir.iterdir() if d.is_dir() and d != keep), key=used, reverse=True)
    gone = []
    for d in vers[max(0, bound - 1):]:
        try:
            shutil.rmtree(d)
            gone.append(d)
        except OSError:
            pass
    return gone


def checkout_of(root: Path) -> tuple[str, str]:
    """(ROOT, junctions resolved, as a part's extra records it; the suffix of the parts computed from its own files)."""
    me = os.path.realpath(root).replace("\\", "/")
    return me, OWN_TAG + hashlib.sha1(me.lower().encode()).hexdigest()[:8]


def home_of(data: Path) -> Path:
    """The checkout a data root belongs to (its parent, junctions resolved)."""
    return Path(os.path.realpath(data)).parent


def own_tops(root: Path, home: Path) -> Callable[[str], bool]:
    """Whether a top folder of checkout ROOT (logs, runs, jobs, benchmark) is its own rather than HOME's (the data
    root's checkout), junctions resolved; cached per folder."""
    tops: dict[str, bool] = {}

    def own(top: str) -> bool:
        if top not in tops:
            tops[top] = os.path.realpath(root / top) != os.path.realpath(home / top)
        return tops[top]
    return own


def own_part(part: str, extra: str, rels: Iterable[str], root: Path, own: Callable[[str], bool]) -> tuple[str, str]:
    """(part, extra) as stored, given the part's sources as Registry.rel records them (RELS): suffixed with checkout
    ROOT's tag, and its extra naming it, when one source is in a folder of its own (OWN: own_tops); unchanged when every
    source is the data root's, outside every checkout, or the data root's checkout's."""
    for r in rels:
        top = r.split("/", 1)[0]
        if r.startswith("data/") or Path(r).is_absolute() or top in ("", ".", ".."):
            continue
        if own(top):
            me, tag = checkout_of(root)
            return f"{part}{tag}", f"{extra}{OWN_EXTRA}{me}"
    return part, extra


def needed_elsewhere(f: Path, kf: Path, exists: Callable[[str, list[Path]], bool], roots: list[Path]) -> bool:
    """Whether part file F (key file KF) may still be read by some checkout: one of its recorded primary sources
    exists (EXISTS(rel, checkouts)) in the checkout its extra names, else in one of ROOTS; or it has no key yet and is
    young (being written: the key comes last)."""
    try:
        k = json.loads(kf.read_text(encoding="utf-8"))
    except FileNotFoundError:
        try:
            return time.time() - f.stat().st_mtime < KEYLESS_GRACE_S
        except FileNotFoundError:
            return False
    except (OSError, ValueError):
        return True                                  # unreadable now (being replaced): left for a later pass
    extra = k.get("extra") or ""
    at = [Path(extra.rsplit(OWN_EXTRA, 1)[1])] if OWN_EXTRA in extra else roots
    return any(exists(r, at) for r in k.get("primary") or [])


def prune(d: Path, kd: Path, keep: set[str], tag: str, still_needed: Callable[[Path, Path], bool]) -> None:
    """Delete the part files in D (their key files in KD) that are neither in KEEP (part names; each also with this
    checkout's TAG) nor STILL_NEEDED(part file, key file)."""
    keep = {part_file(k) + t for k in keep for t in ("", tag)}
    for f in d.glob("*.parquet"):
        if f.stem not in keep and not still_needed(f, kd / f"{f.stem}.key.json"):
            f.unlink(missing_ok=True)
            if kd == d:
                (d / f"{f.stem}.key.json").unlink(missing_ok=True)


def parts_sql(files: list[Path]) -> str:
    """The read_parquet list of a table's part FILES; PartsGone when one no longer exists (a view over a deleted part
    stopped every query naming the table: IDEAS I-397)."""
    gone = [f for f in files if not f.is_file()]
    if gone:
        raise PartsGone(f"{len(gone)} of its {len(files)} cached part(s) were deleted after they were built or found "
                        f"fresh, e.g. {gone[0]}")
    return ", ".join("'" + f.as_posix().replace("'", "''") + "'" for f in files)


LOCKS = ".build-locks"        # under the cache: one lock file per table being built (build_lock)
LOCK_POLL_S = 0.5
LOCK_SAY_S = 60               # a waiter says whom it waits for this often


def _holder(p: Path) -> tuple[int, float] | None:
    """The lock's holder: its pid and that process's create time (None while being written or unreadable)."""
    try:
        pid, made = p.read_text(encoding="utf-8").split()[:2]
        return int(pid), float(made)
    except (OSError, ValueError):
        return None


def _alive(holder: tuple[int, float]) -> bool:
    """Whether the lock's holder still runs: its pid exists with the same create time (Windows reuses pids soon, so
    a pid alone would keep a dead build's lock held by an unrelated process, hanging every build)."""
    import psutil
    try:
        return bool(abs(psutil.Process(holder[0]).create_time() - holder[1]) < 0.01)
    except psutil.Error:
        return False


def _me() -> str:
    import psutil
    return f"{os.getpid()} {psutil.Process().create_time()!r}\n"


@contextmanager
def build_lock(cache: Path, table: str, say: Callable[[str], None]) -> Generator[None]:
    """One process at a time builds TABLE in CACHE (IDEAS I-482, 2026-12-05): -n test workers, agents' reg.py and jobs
    reading one data root's cache each built the same cold parts at once (a 20 s test took 472 s under -n 3, the CPU
    shared by duplicate builds). The others wait here, then find the parts fresh. A lock whose process is gone (pid and create time) is
    taken over (a crash); a live holder is waited for, said every LOCK_SAY_S. The lock is the build's own process's:
    a nested build of another table takes that table's lock (the tables' dependencies have no cycle)."""
    d = Path(cache) / LOCKS
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{part_file(table)}.lock"
    said: float | None = None              # never said yet (monotonic time may start near 0: a fresh boot)
    t0 = time.monotonic()
    while True:
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except PermissionError:                 # Windows: a lock file pending deletion refuses O_EXCL with EACCES
            time.sleep(LOCK_POLL_S)             # (its holder just released it): wait, as for a held lock
            continue
        except FileExistsError:
            holder = _holder(p)
            if holder is None and time.time() - _mtime(p) < 5:
                time.sleep(LOCK_POLL_S)         # its holder is writing its pid
                continue
            if holder is None or not _alive(holder):
                _unlink(p)                      # its holder died (or its pid now names another process): taken over
                continue
            if said is None or time.monotonic() - said >= LOCK_SAY_S:
                say(f"waiting for process {holder[0]}, which builds this table ({time.monotonic() - t0:.0f} s so far)")
                said = time.monotonic()
            time.sleep(LOCK_POLL_S)
    try:
        os.write(fd, _me().encode())
        os.close(fd)
        yield
    finally:
        if (h := _holder(p)) and h[0] == os.getpid():
            _unlink(p)


LOCK_UNLINK_S = 10.0


def _unlink(p: Path) -> None:
    """Delete the lock file P. On Windows a waiter reading the holder's pid (_holder) has the file open without
    FILE_SHARE_DELETE for that instant, and the delete fails with WinError 32 (I-550: a build failed on releasing its
    lock under -n workers): tried again until it goes, for LOCK_UNLINK_S, then the error is raised."""
    t0 = time.monotonic()
    while True:
        try:
            p.unlink(missing_ok=True)
            return
        except PermissionError:
            if time.monotonic() - t0 >= LOCK_UNLINK_S:
                raise
            time.sleep(0.02)


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def build_twice(build: Callable[[], None], say: Callable[[str], None], cache: Path, table: str) -> None:
    """BUILD() TABLE of CACHE, one builder at a time (build_lock); when its parts were deleted under it (PartsGone)
    once more, saying so (SAY); a second time it stops, naming the cache."""
    where = f"{cache} (registry: {table})"
    with build_lock(cache, table, say):
        try:
            build()
            return
        except PartsGone as e:
            say(f"{e}; building it again")
        try:
            build()
        except PartsGone as e2:
            raise CuneiformError(reason=f"{e2}, twice: another process keeps deleting the parts of the cache {where}; a "
                                        "scratch cache (CUNEIFORM_REGISTRY_CACHE) avoids it") from e2
