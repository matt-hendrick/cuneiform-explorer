"""The portable reader's on-disk records, typed (IDEAS I-418, the cuneiform.ondisk style: one pydantic model per
record, one reader and one writer, the shape checked both ways; the base, Record, is ondisk_base's).

  ReleaseIndex     <release>/release.json             a model release's index (portable.release.build writes it,
                                                      read_index reads it, fetched)
  ReleaseManifest  <release>/manifest-<period>.json   a period's files and read settings (build writes it;
                                                      install, manifest_of and checkpoint read it; checkpoint writes a
                                                      provisional one)
  Installed        <home>/data/releases/installed.json   what setup installed, per period (install, checkpoint)
  HomeConfig       <home>/config.json                 the release URL setup last used (portable.cli)
  PortableRead     <home>/runs/<run>/portable.json    a portable read's record (portable.read.read)
  ObjectTypes      <home>/runs/_<run>/object_types.json   the CDLI object type of each P-number read
  DoubtFile        <home>/runs/_<run>/doubt.json      the release's doubt rule, for edition_atf.py --doubt

Every writer here wrote with write_text's platform line ending, so the records keep it (NEWLINE None): a file is
written byte for byte as before."""
from __future__ import annotations

from typing import Any, ClassVar

from pydantic import ConfigDict, Field, model_validator

from .ondisk_base import Record

FORMAT = "cuneiform-release/1"          # the release format this reader knows (portable.release.FORMAT)


class ReleaseIndex(Record):
    """release.json: the format, the version, when and from what commit it was built, and each period's manifest
    with its SHA-256."""
    NAME: ClassVar[str] = "release.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # build's layout: indent 1, ASCII, the platform's line ending
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    format: str
    version: str
    built: str

    @model_validator(mode="before")
    @classmethod
    def _format_first(cls, data: Any) -> Any:
        """Another format's index is refused as that, before its shape is checked."""
        if isinstance(data, dict) and data.get("format") != FORMAT:
            raise ValueError(f"format {data.get('format')!r}, this reader knows {FORMAT}")
        return data
    commit: str | None
    recipe_updated: str | None = None
    periods: dict[str, str]
    manifests: dict[str, str]


class ManifestFile(Record):
    """One file of a manifest: its role, stored name, SHA-256, size and where setup installs it."""
    NAME: ClassVar[str] = "manifest file"
    role: str
    name: str
    sha256: str
    size: int
    install: str


class ReleaseManifest(Record):
    """manifest-<period>.json (portable.release's module doc): the period's model, LM and word model, their paths,
    the doubt rule, the read settings, the recipe record, the deviations and every file. A release built before the
    words (or the doubt rule) has none; a provisional checkpoint's manifest (portable.checkpoint) says so."""
    model_config = ConfigDict(strict=True, extra="allow", frozen=True, populate_by_name=True)
    NAME: ClassVar[str] = "release manifest"
    TRAILING_NEWLINE: ClassVar[bool] = False           # build's layout: indent 1, UTF-8, the platform's line ending
    NEWLINE: ClassVar[str | None] = None
    format: str
    version: str
    period: str
    name: str
    model: str
    lm: str
    words: dict[str, Any] | None = None
    paths: dict[str, str]
    doubt: dict[str, Any] | None = None
    read_: dict[str, Any] = Field(alias="read")         # "read" would hide Record.read
    recipe: dict[str, Any]
    deviations: list[str]
    files: list[ManifestFile]
    provisional: dict[str, Any] | None = None
    packs: dict[str, dict[str, Any]] | None = None      # the optional packs built with it, by SHA-256 (I-586)


class PackIndex(Record):
    """pack.json: a release's optional pack (the PyTorch weights, IDEAS I-586): the format, the pack, the release
    version it belongs to, when and from what commit, and each period's pack manifest with its SHA-256."""
    NAME: ClassVar[str] = "pack.json"
    TRAILING_NEWLINE: ClassVar[bool] = False
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    format: str
    pack: str
    version: str
    built: str
    commit: str | None
    periods: dict[str, str]
    manifests: dict[str, str]

    @model_validator(mode="before")
    @classmethod
    def _format_first(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("format") != FORMAT:
            raise ValueError(f"format {data.get('format')!r}, this reader knows {FORMAT}")
        return data


class PackManifest(Record):
    """pack-<pack>-<period>.json: the period's files in the pack (installed where the release's manifest paths
    expect them)."""
    NAME: ClassVar[str] = "pack manifest"
    TRAILING_NEWLINE: ClassVar[bool] = False
    NEWLINE: ClassVar[str | None] = None
    format: str
    pack: str
    version: str
    period: str
    files: list[ManifestFile]


class InstalledPack(Record):
    """A pack installed onto a period (installed.json "packs"): its manifest's path and SHA-256, the release manifest
    it was installed onto (by SHA-256), where it came from and when."""
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, populate_by_name=True)
    NAME: ClassVar[str] = "installed pack"
    manifest: str
    manifest_sha256: str
    for_manifest_sha256: str
    from_: str = Field(alias="from")
    installed: str


class InstalledPeriod(Record):
    """One period of installed.json: the release version, its manifest's path and SHA-256, where it came from and
    when; a provisional checkpoint's also its record and the release entry it stands on (base); the packs installed
    onto it (I-586)."""
    model_config = ConfigDict(strict=True, extra="allow", frozen=True, populate_by_name=True)
    NAME: ClassVar[str] = "installed period"
    version: str
    manifest: str
    manifest_sha256: str
    from_: str = Field(alias="from")                   # "from" is a keyword
    installed: str
    provisional: dict[str, Any] | None = None
    base: InstalledPeriod | None = None
    packs: dict[str, InstalledPack] | None = None


class Installed(Record):
    """installed.json: {"periods": {period: InstalledPeriod}}."""
    NAME: ClassVar[str] = "installed.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # install's layout: indent 1, ASCII, the platform's line ending
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    periods: dict[str, InstalledPeriod]


class HomeConfig(Record):
    """The portable home's config.json: the release URL the last setup used."""
    NAME: ClassVar[str] = "portable home config.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # cli's layout: indent 1, ASCII, the platform's line ending
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    release_url: str | None = None


class PortableRead(Record):
    """runs/<run>/portable.json: what a portable read did (portable.read.read): the release, the device, the inputs,
    the crops and detector folders, the object types, the envelope, the words and edition steps, the small faces, the
    read settings, the deviations and when; a provisional checkpoint's read is stamped (portable.provisional)."""
    NAME: ClassVar[str] = "portable.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # read's layout: indent 1, UTF-8, the platform's line ending
    NEWLINE: ClassVar[str | None] = None
    portable: str
    run: str
    period: str
    release: dict[str, Any]
    device: str
    redetect_device: str | None = None                  # the 2x pass's device: the read's own (F-0229); None before
    engine: dict[str, Any] | None = None                # the networks' engine and its files (I-546); None: torch
    inputs: list[dict[str, Any]]
    crops_dir: str
    detr_dir: str
    object_types: str | None
    envelope: dict[str, Any]
    words: dict[str, Any] | None = None                 # a read before the words had none
    edition: dict[str, Any] | None = None
    small_faces: list[Any] | None = None
    # per tablet, its per-surface review advisories (cuneiform.advisories, I-712); None: a read before them
    advisories: dict[str, list[dict[str, Any]]] | None = None
    read_settings: dict[str, Any]
    deviations: list[str]
    written: str
    provisional: dict[str, Any] | None = None           # a provisional checkpoint's read (provisional.stamp)


class ObjectTypes(Record):
    """runs/_<run>/object_types.json: where the types came from and {P-number: its CDLI object type}."""
    NAME: ClassVar[str] = "object_types.json"
    TRAILING_NEWLINE: ClassVar[bool] = False           # read's layout: indent 1, ASCII, the platform's line ending
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    source: str
    types: dict[str, str | None]


class DoubtFile(Record):
    """A file holding a doubt rule (edition.Doubt.as_dict) under "doubt": the portable read's doubt.json, or an
    atf.json (whose rule is null when the edition marks no doubt)."""
    NAME: ClassVar[str] = "doubt rule file"
    TRAILING_NEWLINE: ClassVar[bool] = False           # read's layout: indent 1, ASCII, the platform's line ending
    ENSURE_ASCII: ClassVar[bool] = True
    NEWLINE: ClassVar[str | None] = None
    doubt: dict[str, Any] | None
