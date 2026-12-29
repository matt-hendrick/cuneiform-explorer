"""Strict period settings for the Explorer builder. A sign-only declaration excludes full-read settings."""

import json
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, ValidationError, model_validator

from cuneiform.errors import ConfigError

from . import credits as CR, files as F
from .figures import Status
from .rows import Strict


class GoldConfig(Strict):
    """A validation-only gold folder (release.valgold: written by scripts/release/measure_regen.py gold from the
    pinned set files): its folder and its manifest's SHA-256. The builder verifies the folder against the set files
    and the pinned SHA-256, and checks the read's ser.json against its texts."""
    dir: str
    manifest_sha256: str


class MeasureConfig(Strict):
    """A set whose read gives a period's numbers: its read of record (run null), or a named read of that set with why
    it stands in (published as not the read of record, with no record finding, whatever run it names: a set whose
    read of record is pending is measured so); label, the set as the release names it for readers ("held-out Ur III test tablets"). status:
    final_test (a frozen test set, read by the drafts' model), validation (a frozen validation or dev set) or
    historical (an earlier figure on any set, a set that is not frozen included, whose run must then be named; such a
    figure is published as not from a frozen benchmark; figures.Status). model_label: the public name of the reader
    when the read is not the drafts' model's (validation and historical figures only; never a research name), else
    null. The builder refuses
    a status the set's frozen role does not allow, a stand-in read of another set, and a test figure under any other
    status (measures.measure). exclusions: the frozen set's tablets left out by rule before any reading, each id
    with its public reason (a held-out benchmark tablet, a tablet screened out for links to the reader's training
    material); they leave the comparison, so set_tablets less these is its denominator. refusals: the set's other
    tablets the read does not score, each id with its public reason (e.g. a tablet whose photo the catalogue lookup
    refused): the read may cover part of its set (records.read_set_code finds the parent), and its predictions,
    ser.json and scorecard must hold exactly the set less both (and less the predicted tablets ser.json counts as
    without gold, refused as such by the builder). gold: the validation-only gold folder the read was scored on
    (release.valgold; its folder and the manifest SHA-256 it must have), None for the data root's gold. screen: the
    pinned screen the exclusions other than held-out tablets are exactly (measures.SCREENS, e.g.
    "release_lm_exposure_v1"; None: no screen, so only held-out tablets are excluded). runs: the isolated runs root
    the read was regenerated into (scripts/release/measure_regen.py regen; absolute), None for the build's runs root.
    A validation figure is quoted from a regenerated read only: its receipt (release.receipt) binds its gold."""
    set: str
    label: str
    status: Status
    run: str | None
    why: str | None
    model_label: str | None
    refusals: dict[str, str]
    exclusions: dict[str, str] = Field(default_factory=dict)
    gold: GoldConfig | None = None
    screen: str | None = None
    runs: str | None = None


class CalibrationConfig(Strict):
    run: str
    why: str


class SampleConfig(Strict):
    n: int
    seed: str
    proveniences: list[str]


class MatchingConfig(Strict):
    """The draft-to-edition matching record to quote (match-eval's output on the period's drafts, a file of this
    repository)."""
    record: str


class FactsConfig(Strict):
    """A period's facts and how their years are judged (cuneiform.release.years): the settings, the validation read
    they were chosen on, and why, in plain words."""
    support: int
    purity: float
    distance: float
    tuned_on: str
    why: str


class CohortConfig(Strict):
    """A period whose photos were staged as a backlog cohort (I-544, cuneiform.jobs.backlog_cohort): the cohort root
    (an absolute directory, e.g. a folder on another drive), the manifest version and its folder (absolute), and the
    manifest's pinned SHA-256. The builder verifies the cohort (verify_cohort) and reads the period's photos only from
    its image folder (ROOT/img): never DATA/img, never the network."""
    root: str
    manifest_version: str
    manifest: str
    manifest_sha256: str


Positions = Literal["raw", "ur3-witness-v1-nosnap"]
# The spelling a period's drafts write (I-747): "v7" also posts its editions' v7 sign names beside their v5 ones, so a
# draft phrase in v7 names finds its edition and a literal v5 query still does; search only, never training or scoring.
EditedParse = Literal["v5", "v7"]
# the read's detector box files behind the missing-text advisories (TabletRow.advisories, I-712): "required" stops the
# build on a face read without its box file, naming the object and surface; "optional" leaves that face unchecked
DetectorEvidence = Literal["required", "optional"]


class PeriodConfig(Strict):
    """Omit positions to apply the matching profile and enforce its fit; a read no profile applies to then stops
    (I-689), so a period without one states raw. Explicit raw keeps uncalibrated
    emissions for analysis, hidden from photo overlays. The no-snap profile is for private rehearsal only."""
    period: str
    run: str
    measured: dict[str, MeasureConfig]
    confirmation_report: str | None = None
    calibration: CalibrationConfig
    line_threshold: F.Threshold
    facts: FactsConfig | None
    matching: MatchingConfig | None
    sample: SampleConfig | None
    edited: F.EditedScope
    cohort: CohortConfig | None = None
    positions: Positions | None = None
    edited_parse: EditedParse = "v5"
    detector_evidence: DetectorEvidence = "optional"


class SignOnlyConfig(Strict):
    """measured: the period's figures ({} when it has none); they carry no character error rate, since the period
    publishes no words."""
    period: str
    run: str
    measured: dict[str, MeasureConfig]
    sample: SampleConfig | None
    edited: F.EditedScope
    sign_only_reason: str
    confirmation_report: str | None = None
    columns: Literal["width"] | None = None
    cohort: CohortConfig | None = None
    edited_parse: EditedParse = "v5"
    detector_evidence: DetectorEvidence = "optional"

    def check_read(self, code: str, env: dict[str, str]) -> None:
        if (recorded := env.get("READ_PERIOD")) != code:
            raise ConfigError(subject=self.run, reason=f"read period {recorded!r} differs from release period {code}")
        if (columns := env.get("COLUMNS")) != self.columns:
            raise ConfigError(subject=self.run, reason=f"read COLUMNS {columns!r} differs from requested {self.columns!r}")


class PinnedFile(Strict):
    path: str
    sha256: str


PhotoCredits = PinnedFile


class ReleaseConfig(Strict):
    """model_version: the version of Cuneiform Reader the drafts are released under (benchmark/records/
    public_models.json, cuneiform.release.model_names, which states the version policy): every model is named from
    it, and each period's reads must be of the models it binds."""
    model_version: str
    catalogue_views: PinnedFile | None = None
    reviewed_views: PinnedFile | None = None
    photo_credits: PhotoCredits | None = None
    envelope_credits: PhotoCredits | None = None
    inline_licences: tuple[str, ...] = ()   # caption licence labels shown inline (credits.LICENCE_URLS keys; I-689)
    release: str
    cdli_snapshot: str
    periods: dict[str, PeriodConfig | SignOnlyConfig]

    def check_matching(self, code: str, period: PeriodConfig | SignOnlyConfig) -> None:
        if period.edited_parse == "v7" and isinstance(period, PeriodConfig) and period.matching is not None:
            raise ConfigError(subject=code, reason="matching figures do not identify a v7 edition index")

    def v7_periods(self) -> list[str]:
        """The period codes whose editions are also posted in v7 sign names (edited_parse "v7")."""
        return sorted(c for c, p in self.periods.items() if p.edited_parse == "v7")

    @model_validator(mode="after")
    def check_catalogue_views(self) -> Self:
        if self.catalogue_views is not None and self.photo_credits is None:
            raise ValueError("catalogue_views requires photo_credits")
        return self


class _Pairs(list[tuple[str, Any]]):
    """A JSON object's members in document order, duplicates kept (json.loads object_pairs_hook)."""


def _duplicate_key(node: Any, where: str) -> tuple[str, str] | None:
    """The first duplicated object key in a parsed document (depth first, document order) and its dotted path
    (periods.mb; list items as [i]), or None."""
    if isinstance(node, _Pairs):
        seen: set[str] = set()
        for key, value in node:
            at = f"{where}.{key}" if where else key
            if key in seen:
                return key, at
            seen.add(key)
            if found := _duplicate_key(value, at):
                return found
    elif isinstance(node, list):
        for i, value in enumerate(node):
            if found := _duplicate_key(value, f"{where}[{i}]"):
                return found
    return None


def refuse_duplicate_keys(raw: bytes, source: str) -> None:
    """Refuse a JSON document that repeats a key in any object: JSON parsers keep the last copy silently (I-694: a
    repeated period whose last copy lacked its cohort fell back to data/img). Call it only on text pydantic parsed as
    JSON (load_config), so pydantic's own refusals of malformed JSON (BOM, encoding, depth) come first, unchanged."""
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_Pairs)
        found = _duplicate_key(doc, "")
    except (ValueError, RecursionError) as e:   # pydantic parsed it, so this would be a parser disagreement
        raise ConfigError(subject=source, reason=f"cannot check the JSON for duplicate keys: {e}") from None
    if found:
        key, at = found
        raise ConfigError(subject=source, reason=f"duplicate JSON key {key!r} at {at}: each key may appear once "
                                                 "per object", setting=at)


def load_config(path: Path, content: bytes | None) -> ReleaseConfig:
    """The release config at path, or the bytes a caller read from it (build hashes the same bytes it parses)."""
    raw = path.read_bytes() if content is None else content
    source = str(path) if content is None else f"{path} (supplied bytes)"
    try:
        cfg = ReleaseConfig.model_validate_json(raw)
    except ValidationError as e:
        if not any(err["type"] == "json_invalid" for err in e.errors()):
            refuse_duplicate_keys(raw, source)   # a repeated key may be why validation failed (the last copy won)
        raise ConfigError(subject=str(path), reason=f"not a release config:\n{e}") from None
    refuse_duplicate_keys(raw, source)
    if unknown := sorted(set(cfg.inline_licences) - set(CR.LICENCE_URLS)):
        raise ConfigError(subject=str(path), reason=f"inline_licences names unknown licence labels {unknown}")
    for code, p in cfg.periods.items():
        cfg.check_matching(code, p)
        if isinstance(p, SignOnlyConfig):
            if p.columns is not None and code != "ed3":
                raise ConfigError(subject=str(path), reason="only ED III sign-only drafts support columns")
            if not p.sign_only_reason.strip():
                raise ConfigError(subject=str(path), reason=f"period {code} needs a nonblank sign_only_reason")
        elif p.confirmation_report is None and "test" not in p.measured:
            raise ConfigError(subject=str(path), reason=f"period {code} names no test set (measured.test)",
                              setting="measured.test")
        if "test" in p.measured and p.measured["test"].status != "final_test":
            raise ConfigError(subject=str(path), reason=f"period {code}'s measured.test is a "
                                                        f"{p.measured['test'].status} figure: the test entry holds the "
                                                        "final test alone", setting="measured.test.status")
    return cfg
