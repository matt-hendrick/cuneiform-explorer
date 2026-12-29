"""Typed records of the data builds and the comparisons (IDEAS I-418, round 9), each with one reader and one writer:

  SetBuilds          a round's build.json (derived/i244, derived/i300): each face set built, its drops.json counts
  ColumnLabelsBuild  a column-detector label set's build.json, by the script that wrote it: build_column_labels
  HandMarksBuild     (coldet_ob_v1), the hand marks (coldet_ob_hand_v1) and their exclusions (coldet_ob_hand_v2);
  HandExcludeBuild   coldet_build reads whichever a folder holds (column_detector_train reads its labels version)
  RoundPool          derived/i244/pool.json, the MB round's candidates (mb_round_build pool)
  PairsFile          the paired-CI JSON of a comparison (widened_pairs.py --json, power.py pool --pairs-json), which
                     the job library's trunk reads (jobs/trunk.py outcomes, write_verdict)

A model's vocab.json is cuneiform.ondisk_vocab.VocabFile; the SOURCE.json records (a fetched or staged folder's
provenance) are in cuneiform.ondisk_sources. A file name is
shared by unrelated shapes (pool.json and build.json each have several writers), so each record is named for its
writer. Every record was checked against every file of its shape on disk when written: they
read equal and rewrite byte for byte (the writers' own layouts are kept: indent, ASCII or not, the line ending and the
trailing newline). A record that is missing stops with MissingInputError, one that is not JSON or not its shape with
ConfigError (errors.py, IDEAS I-588; ondisk_typed.DataRecord), the message naming the file and every field that is
wrong. A new module (not
ondisk_base or ondisk_files) because the registry hashes those whole (registry.schema CODE_OF); no registry table reads
these records."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import ConfigDict

from .errors import ConfigError, MissingInputError
from .ondisk_base import Num, Record
from .ondisk_typed import DataRecord


# ---- build.json: a round's face sets (derived/i244, derived/i300) ---------------------------------------------------
class FaceSetBuilt(Record):
    """One face set of a round's build.json: its drops.json counts as the round's build copied them
    (ondisk_files.FaceSetDrops). photo_gold_warnings: written by the I-244 round (null where the set had none), not by
    the I-300 one (scripts/data/new_pairs_fetch.py)."""
    NAME: ClassVar[str] = "build.json face set"
    faces: int
    tablets: int
    dropped: dict[str, int]
    error_ids: list[str]
    gold_parse: str
    lists: dict[str, Any]
    photo_gold_warnings: list[Any] | None = None


class SetBuilds(DataRecord):
    """A round's build.json ({face set: FaceSetBuilt}): mb_round_build build (derived/i244) and new_pairs_fetch.py
    build (derived/i300, which writes it itself: an I-472 module)."""
    model_config = ConfigDict(strict=True, extra="allow", frozen=True)
    __pydantic_extra__: dict[str, FaceSetBuilt]  # ty: ignore[incompatible-mutable-override]  (pydantic's typed extra fields)
    NAME: ClassVar[str] = "build.json"
    DEFAULT: ClassVar[Any] = sorted                     # mb_round_build.jdump's layout: indent 1, UTF-8, a newline
    ENSURE_ASCII: ClassVar[bool] = False


# ---- build.json: a column-detector label set -------------------------------------------------------------------------
class _ColDetBuild(DataRecord):
    """What every column-detector label set's build.json holds: its labels version, the script and the commit.
    Written with json.dumps(indent=1) through write_text: ASCII, the platform's line ending, no newline at the end."""
    NAME: ClassVar[str] = "build.json"
    TRAILING_NEWLINE: ClassVar[bool] = False
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    labels: str
    commit: str


class ColumnLabelsBuild(_ColDetBuild):
    """cuneiform.column_labels (scripts/data/build_column_labels.py): the gold-derived labels (coldet_ob_v1)."""
    script: Literal["scripts/data/build_column_labels.py"]
    placements: list[str]
    multi_source: str
    neg_source: str
    photos: str
    neg_asked: int
    neg_pool: int
    seed: int
    exclusions: str
    n_excluded_ids: int
    gold: dict[str, Any]
    cut: str
    max_side: int
    split_tune: Num
    faces: dict[str, dict[str, int]]
    tablets: int
    drops: list[dict[str, Any]]


class HandMarksBuild(_ColDetBuild):
    """scripts/studies/i349_hand_columns.py build: the hand-marked labels (coldet_ob_hand_v1)."""
    script: Literal["scripts/studies/i349_hand_columns.py"]
    source: str
    placement: str
    protocol: str
    tiers: dict[str, str]
    marker: str
    counts: dict[str, Any]
    labels_sha1: str
    left_out: list[dict[str, Any]]


class HandExcludeBuild(_ColDetBuild):
    """scripts/studies/i349_hand_columns.py exclude: a hand label set less the excluded tablets (coldet_ob_hand_v2);
    protocol, tiers and marker copied from its source's build (None where the source had none)."""
    script: Literal["scripts/studies/i349_hand_columns.py exclude"]
    source: str
    source_labels: str | None
    source_sha1: str
    placement: str
    exclusions: dict[str, str]
    read_check: str
    counts: dict[str, Any]
    labels_sha1: str
    left_out: list[dict[str, Any]]
    gate_split: dict[str, Any] | None
    protocol: str | None
    tiers: dict[str, str] | None
    marker: str | None


COLDET_BUILDS: dict[str, type[ColumnLabelsBuild] | type[HandMarksBuild] | type[HandExcludeBuild]] = {
    "scripts/data/build_column_labels.py": ColumnLabelsBuild, "scripts/studies/i349_hand_columns.py": HandMarksBuild,
    "scripts/studies/i349_hand_columns.py exclude": HandExcludeBuild}


def coldet_build(path: Path | str) -> ColumnLabelsBuild | HandMarksBuild | HandExcludeBuild:
    """A column-detector label set's build.json, checked as the record of the script it names (COLDET_BUILDS); a
    script none of them is stops (ConfigError)."""
    p = Path(path)
    if not p.is_file():
        raise MissingInputError(reason=f"{p}: no {_ColDetBuild.NAME}", path=str(p))
    text = p.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ConfigError(reason=f"{p}: not JSON ({e})") from None
    script = data.get("script") if isinstance(data, dict) else None
    if script not in COLDET_BUILDS:
        raise ConfigError(reason=f"{p}: not a column-detector label set's build.json (its script {script!r}, not one "
                                 f"of {', '.join(COLDET_BUILDS)})")
    return COLDET_BUILDS[script].loads(text, str(p))


# ---- derived/i244/pool.json ------------------------------------------------------------------------------------------
class RoundPool(DataRecord):
    """The MB round's pool (cuneiform.mb_round_build pool, derived/i244/pool.json): the rules and versions it was
    drawn under, what each source's funnel kept and left out, and the candidates by source (orc, np, cdlip2: rows
    of the round's candidate fields, each with an id)."""
    NAME: ClassVar[str] = "pool.json"
    DEFAULT: ClassVar[Any] = sorted                     # mb_round_build.jdump's layout: indent 1, UTF-8, a newline
    ENSURE_ASCII: ClassVar[bool] = False
    date: str
    oracc_converter: str
    ebl_converter: str
    gold_parse: str
    near_copies: str
    museum_key_rule: str
    museum_twins: str
    reference_texts: int
    near_copy_hits: dict[str, Any]
    composition_hits: dict[str, Any]
    funnel: dict[str, dict[str, int]]
    left_out: dict[str, dict[str, int]]
    candidates: dict[str, list[dict[str, Any]]]


# ---- the paired-CI JSON of a comparison ------------------------------------------------------------------------------
class WidenedPair(Record):
    """One seed-matched pair of widened_pairs.py (cuneiform.widened_pairs.widened_pair): ARM - CONTROL's sign F1."""
    NAME: ClassVar[str] = "pair"
    d: Num
    half: Num
    lo: Num
    hi: Num
    clears: Literal["above", "below"] | None
    equivalent: bool
    n_tablets: int
    sigma: Num
    equiv: Num
    control: str
    arm: str


class PooledPair(Record):
    """power.py pool's one pair (cuneiform.widened_pairs.pooled_pair): the pooled difference over several sets, the
    pooling's weights, spread and per-set numbers under "pooled"."""
    NAME: ClassVar[str] = "pooled pair"
    d: Num
    half: Num
    lo: Num
    hi: Num
    clears: Literal["above", "below"] | None
    equivalent: bool
    n_tablets: int
    equiv: Num
    pooled: dict[str, Any]


class Direction(Record):
    """§82's direction rule over the pairs (cuneiform.widened_pairs.direction_rule)."""
    NAME: ClassVar[str] = "direction"
    mean_d: Num
    pairs_below: list[int]
    passes: bool
    n_pairs: int


class PairsFile(DataRecord):
    """A comparison's paired-CI JSON: widened_pairs.py --json (pairs of WidenedPair, the exclude file or None) or
    power.py pool --pairs-json (one PooledPair, no exclude). Written with json.dumps(indent=1) through write_text:
    ASCII, the platform's line ending, a newline."""
    NAME: ClassVar[str] = "paired-CI JSON"
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    label: str
    pairs: list[WidenedPair] | list[PooledPair]
    direction: Direction
    exclude: str | None = None
