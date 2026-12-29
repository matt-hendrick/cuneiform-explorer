"""Re-point the modules that hold data paths as module constants (IDEAS I-259, I-326): atf's sign list (use_ref)
and, for a caller that set CUNEIFORM_DATA after importing them, corpus, http, atf and evalsets (use_data_root).

Moved here from cuneiform.paths.data_root (IDEAS I-417, cut C1): dataroot is the lowest module of the package and imports
nothing of it, so the switches that reach up into atf, corpus, http and evalsets live above all four."""
from __future__ import annotations

from pathlib import Path

from . import atf as A
from . import corpus as C
from . import evalsets as E
from . import http as H
from cuneiform.paths.data_root import data_dir


def use_ref(ref: Path | str) -> None:
    """Name signs from the OGSL list under `ref` (a data/ref directory): set atf.REF and drop atf's cached index of
    the list it read before, so that no sign is named from the old one."""
    A.REF = Path(ref)
    A._osl_index.cache_clear()   # noqa: SLF001 (atf's caches of the sign list this switch replaces)
    A._osl_signs.cache_clear()   # noqa: SLF001 (as above)


def use_data_root() -> None:
    """Point corpus (the CDLI snapshots, their caches, the ATF events), http (its cache) and atf (the OGSL sign list)
    at the data root now: they take it at import, so this is for a caller that set CUNEIFORM_DATA after importing
    them, or that pointed them elsewhere. What was read from another root is dropped from the caches. A no-op when
    they already read the data root."""
    data = data_dir()
    snaps = {k: data / v for k, v in C.SNAPSHOT_DIRS.items()}
    if dict(C.SNAPSHOTS) != snaps or data / "derived" != C.CACHE or data / C.EVENTS.name != C.EVENTS:
        C.DATA = data
        C.SNAPSHOTS.clear()
        C.SNAPSHOTS.update(snaps)
        C.CACHE, C.EVENTS = data / "derived", data / C.EVENTS.name
        C._catalogue.cache_clear()   # noqa: SLF001 (corpus's caches of the old root's catalogue and texts)
        C._texts.cache_clear()       # noqa: SLF001 (as above)
        E._CAT_MUS = None            # noqa: SLF001 (the museum numbers evalsets read from the old catalogue)
    H.CACHE = data / "cache"
    if Path(A.REF) != data / "ref":
        use_ref(data / "ref")
