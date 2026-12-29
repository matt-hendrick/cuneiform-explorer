"""The typed SOURCE.json records (IDEAS I-418, round 9): where a fetched or staged data folder came from, one record
per writer (the name is shared by unrelated shapes), each with one reader and one writer (ondisk_typed.DataRecord: a
missing file stops with MissingInputError, a malformed one with ConfigError):

  OraccSource        data/ext/oracc_mb/SOURCE.json (cuneiform-lab corpus mb-gold-census fetch-oracc)
  EblDeltaSource     data/ext/ebl_api_mb_delta/SOURCE.json (mb-gold-census fetch-ebl; the registry's eBL tables
                     read its not_in_export)
  PhotoCheckSource   the CDLI photo check's SOURCE.json (cuneiform.registry.photo_heads)
  EnvelopeSource     data/ext/cdli_envelope/SOURCE.json (scripts/data/envelope_photos.py)
  TwinPhotosSource   a twin-photo set's SOURCE.json (cuneiform.cdli_twin_fetch): one entry per set name
  StagedSource       a staged self-training backlog's SOURCE.json (selftrain_census.py stage)

Each was checked against every file of its shape on disk when written: they read equal and rewrite byte for byte (the
writers' layouts kept). Hand-made folders' SOURCE.json (a model download's, a label set's) have no writer in the code
and no record. The registry's eBL tables read EblDeltaSource's not_in_export only to list their files, which they record:
this module is waived from their code keys (registry.schema EBL_DELTA_WAIVED), so a change here rebuilds no table."""
from __future__ import annotations

from typing import Any, ClassVar

from pydantic import ConfigDict

from .ondisk_base import Num, Record
from .ondisk_typed import DataRecord


# ---- SOURCE.json -----------------------------------------------------------------------------------------------------
class OraccProject(Record):
    """One Oracc project of oracc_mb/SOURCE.json: its zip and what was read of it. A project that failed has its
    error; one read has its counts and members (fetch_oracc fills a record in as it goes)."""
    NAME: ClassVar[str] = "Oracc project"
    url: str
    done: bool | None = None
    error: str | None = None
    last_modified: str | None = None
    size: int | None = None
    licence: Any = None                                 # the Oracc catalogue's "license", as it is
    timestamp: str | None = None
    n_mb_catalogue: int | None = None
    n_corpus: int | None = None
    mb_corpus: dict[str, list[str]] | None = None
    bad_members: list[str] | None = None
    missing_members: list[str] | None = None


class OraccSource(DataRecord):
    """data/ext/oracc_mb/SOURCE.json (cuneiform-lab corpus mb-gold-census fetch-oracc): every project read, and where
    from. Rewritten after each project, so a run that stopped leaves the projects done so far (fetched_on is written
    last). Layout: indent 1, UTF-8, the platform's line ending, no newline at the end."""
    NAME: ClassVar[str] = "SOURCE.json"
    TRAILING_NEWLINE: ClassVar[bool] = False
    NEWLINE: ClassVar[str | None] = None
    projects: dict[str, OraccProject]
    fetched_from: str | None = None
    user_agent: str | None = None
    project_list: list[str] | None = None
    fetched_on: str | None = None


class EblDeltaSource(DataRecord):
    """data/ext/ebl_api_mb_delta/SOURCE.json (cuneiform-lab corpus mb-gold-census fetch-ebl): the eBL fragments listed as
    Middle Babylonian since the export, and those not in it (fetched one by one beside it). Layout: indent 1, UTF-8,
    the platform's line ending, no newline at the end."""
    NAME: ClassVar[str] = "SOURCE.json"
    TRAILING_NEWLINE: ClassVar[bool] = False
    NEWLINE: ClassVar[str | None] = None
    fetched_on: str
    statistics: dict[str, Any]                          # the eBL API's /statistics, as it answered
    export_fragments: int
    query: str
    signs: list[str]
    listed_mb: int
    listed_in_export: int
    listed: list[str]
    not_in_export: list[str]
    user_agent: str


class PhotoCheckSource(DataRecord):
    """The CDLI photo check's SOURCE.json (cuneiform.registry.photo_heads): the selection (select), each run (run) and
    each extension (select --extend), written by each command in turn, so a record holds what its commands wrote:
    every field is optional (a sample folder holds its runs only). Layout: indent 1, ASCII, the platform's line ending,
    no newline at the end."""
    NAME: ClassVar[str] = "SOURCE.json"
    TRAILING_NEWLINE: ClassVar[bool] = False
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    what: str | None = None
    urls: list[str] | None = None
    method: str | None = None
    selected: str | None = None
    rule: str | None = None
    selected_n: int | None = None
    listed_n: int | None = None
    order: str | None = None
    rate_per_s: Num | None = None
    workers: int | None = None
    script: str | None = None
    runs: list[dict[str, Any]] | None = None
    extensions: list[dict[str, Any]] | None = None


class EnvelopeSource(DataRecord):
    """data/ext/cdli_envelope/SOURCE.json (scripts/data/envelope_photos.py): the envelope photos' source, the user
    agent and rate, each run's record. Layout: indent 1, ASCII, the platform's line ending, no newline at the end."""
    NAME: ClassVar[str] = "SOURCE.json"
    TRAILING_NEWLINE: ClassVar[bool] = False
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    what: str
    source: str
    user_agent: str | None
    rate_per_s: Num
    runs: list[dict[str, Any]]


class TwinPhotos(Record):
    """One set of a twin-photo SOURCE.json (cdli_twin_fetch.write_source)."""
    NAME: ClassVar[str] = "twin-photo set"
    script: str
    source: str
    start: str
    end: str
    user_agent: str
    pause_s: Num
    manifest: str
    rule: str
    photos: list[dict[str, Any]]
    not_downloaded: list[dict[str, Any]]


class TwinPhotosSource(DataRecord):
    """A twin-photo set folder's SOURCE.json ({set name: TwinPhotos}; cuneiform.cdli_twin_fetch, e.g.
    data/ext/na_val_cdli). Layout: indent 1, UTF-8, the platform's line ending, a newline."""
    model_config = ConfigDict(strict=True, extra="allow", frozen=True)
    __pydantic_extra__: dict[str, TwinPhotos]  # ty: ignore[incompatible-mutable-override]  (pydantic's typed extra fields)
    NAME: ClassVar[str] = "SOURCE.json"
    NEWLINE: ClassVar[str | None] = None


class StagedSource(DataRecord):
    """A staged self-training backlog's SOURCE.json (scripts/studies/selftrain_census.py stage, data/backlog_<period>):
    the rule, the tablets staged and each photo's source under the data root. Layout: indent 1, ASCII, the platform's
    line ending, no newline at the end."""
    NAME: ClassVar[str] = "SOURCE.json"
    TRAILING_NEWLINE: ClassVar[bool] = False
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    built: str
    script: str
    period: str
    rule: str
    tablets: int
    photo_not_on_disk: list[str]
    source: dict[str, str]
