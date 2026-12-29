"""The data root: where every module and script finds the data (IDEAS I-326), and REPO, the checkout this code is.

The data root is $CUNEIFORM_DATA when it is set, else this checkout's data/. Every data path is built from
data_dir() (or data_of() for a checkout named on the command line), never from a module's own file location: a
worktree holds only the tracked part of data/ (gold, a few lists), so a path built from the repository folder finds
neither the OGSL sign list, the CDLI snapshots nor their caches there, and a script started as a subprocess would
read the wrong tree. A CUNEIFORM_DATA that names no directory stops the caller (rule 4): a missing data root is never
replaced by another one. tests/repo/test_dataroot.py::test_no_data_path_from_the_file_location holds every other module
to this.

REPO is the one checkout root of src (IDEAS I-417, cut C0): no other module computes it from its own file's depth,
which would silently become src/ when the file moves a package level down. This module imports nothing of the
package, so every layer may use it. The switches that re-point modules holding data paths are in rootswitch, above
the modules they re-point (I-417, cut C1): use_ref (atf's sign list) and use_data_root (atf, corpus, http and
evalsets); archive.checkout_path resolves a path recorded relative to a checkout.

Cold storage (IDEAS I-572, cuneiform.archiving.cold): a folder moved to the cold drive leaves a junction behind and a
line in the data root's COLD.json. data_dir() stops when that index names a cold drive that is absent (cold_guard), so
no reader finds a dangling junction and carries on as if the data were not there (rule 4)."""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

ENV = "CUNEIFORM_DATA"
# this checkout: code, benchmark/, runs/ and logs/, not the data. src/<package path>/<module>.py: as many levels up as
# the module's dotted name has parts, so it holds wherever the module moves (paths.data_root, I-417)
REPO = Path(__file__).resolve().parents[__name__.count(".") + 1]
OGSL = Path("ogsl") / "ogsl" / "ogsl-sl.json"     # the sign list atf reads, under a ref/ directory


COLD_INDEX = "COLD.json"            # in the data root: the cold items (cuneiform.archiving.cold writes it)
COLD_ABSENT_OK = "COLD_ABSENT_OK"   # =<reason>: run without the cold drive, said on stderr


def cold_guard(data: Path) -> None:
    """Stop (FileNotFoundError) when the cold index of the data root DATA names a cold drive that is absent, unless
    COLD_ABSENT_OK gives the reason (said on stderr). No index: nothing is cold, nothing to check."""
    p = data / COLD_INDEX
    if not p.is_file():
        return
    items = json.loads(p.read_text(encoding="utf-8"))["items"]
    missing = sorted({e["root"] for e in items.values() if not Path(e["root"]).is_dir()})
    if not missing:
        return
    names = sorted(e["rel"] for e in items.values() if e["root"] in missing)
    msg = (f"cold storage {', '.join(missing)} is absent: {len(names)} item(s) moved there cannot be read "
           f"({', '.join(names[:5])}{' ...' if len(names) > 5 else ''}; {p})")
    why = os.environ.get(COLD_ABSENT_OK, "").strip()
    if why:
        print(f"{msg}; going on without it: {COLD_ABSENT_OK}={why}", file=sys.stderr)
        return
    raise FileNotFoundError(f"{msg}. Connect the cold drive, or set {COLD_ABSENT_OK}=<reason> (rule 4)")


@lru_cache(maxsize=8)
def _checked(d: str) -> Path:
    """D as the data root, checked once per process: a directory whose cold items' drive is present (cold_guard)."""
    p = Path(d)
    if not p.is_dir():
        raise FileNotFoundError(f"{ENV}={d} is not a directory: the data root is never guessed (rule 4)")
    cold_guard(p)
    return p


def data_dir(repo: Path | str | None = None) -> Path:
    """The data root: $CUNEIFORM_DATA, else REPO/data (REPO: this checkout, or `repo`, a tree a test or a caller
    stands in for it). A child process inherits the variable, so it reads the same tree. A CUNEIFORM_DATA that is not
    a directory stops the caller (FileNotFoundError)."""
    d = os.environ.get(ENV)
    if d not in (None, ""):
        return _checked(d)
    p = (REPO if repo is None else Path(repo)) / "data"
    return _checked(str(p)) if p.is_dir() else p


def data_of(root: Path | str) -> Path:
    """The data of the checkout ROOT, named on a command line (--root): the data root when ROOT is this checkout,
    else ROOT/data (another checkout, read as it is)."""
    root = Path(root)
    return data_dir() if root.resolve() == REPO.resolve() else root / "data"


RESEARCH_MARK = "test_holdout.txt"       # a frozen list every research data root holds and no release ships


def is_portable_home(data_root: Path) -> bool:
    """DATA_ROOT is a portable home's data root: a release is installed there (releases/installed.json), and it is
    not a research data root (the checkout's data/, or one holding the frozen lists, RESEARCH_MARK), which a home set
    up there by mistake would otherwise pass for."""
    d = Path(data_root)
    return ((d / "releases" / "installed.json").is_file() and not (d / RESEARCH_MARK).exists()
            and not (d.name == "data" and d.resolve().parent == REPO.resolve()))
