"""The sealed view a relatives table keyed its evaluation tablets with (I-541, F-0383): which of the sealed sets'
relatives sealedsets.exclusions counts ("v4": every text a frozen file names; "v5": the near-verbatim texts)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from . import sealedsets as SS

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

VIEWS = ("v4", "v5")


def eval_sealed(bench: Callable[[str], Path], version: str | None = None) -> str:
    """The sealed view the relatives file of VERSION (None: the one in force) keyed its evaluation tablets with: its
    recorded "eval_sealed" (build_guard_tables.EVAL_SEALED, from I-541's tables on), else "v4" (frozen_relatives v4 and
    v5 were built over lm_eval_ids under v4). The LM paths that add the sealed sets' tablets and relatives
    (sealedguard.exclusions, so lmbuild.base_inputs; evalsets.lm_eval_ids' default, so the read guard, the clean
    subset's coverage and lmbuild.held_tablets) read the same view as the table in force."""
    v = str(SS.relatives_file(bench, version).get("eval_sealed", "v4"))
    if v not in VIEWS:
        raise ValueError(f"relatives file {version or SS.relatives_version()}: unknown eval_sealed {v!r}")
    return v
